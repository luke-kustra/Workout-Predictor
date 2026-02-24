"""
Inference script for making predictions with trained workout classification model.
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from workout_classifier.model import WorkoutCNN1D
from workout_classifier.dataset import load_preprocessing_artifacts


class WorkoutPredictor:
    """
    Predictor class for real-time workout classification.
    """
    
    def __init__(self, model_path, model_dir='./models', device=None):
        """
        Initialize the predictor.
        
        Args:
            model_path (str): Path to trained model checkpoint
            model_dir (str): Directory containing preprocessing artifacts
            device: Computation device (None for auto-detection)
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load preprocessing artifacts
        self.scaler, self.label_mapping = load_preprocessing_artifacts(model_dir)
        self.num_classes = len(self.label_mapping)
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)

        # Load sequence length from checkpoint (falls back to 128 for old checkpoints)
        self.sequence_length = checkpoint.get('sequence_length', 128)
        
        # Initialize model
        self.model = WorkoutCNN1D(
            input_channels=9,
            num_classes=self.num_classes,
            sequence_length=self.sequence_length,
            dropout_rate=0.5
        ).to(self.device)
        
        # Load model weights
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.eval()
        
        print(f"Model loaded from {model_path}")
        print(f"Device: {self.device}")
        print(f"Number of classes: {self.num_classes}")
        print(f"Classes: {list(self.label_mapping.values())}")
    
    def preprocess_data(self, data):
        """
        Preprocess raw sensor data.
        
        Args:
            data (np.ndarray or pd.DataFrame): Raw sensor data
            
        Returns:
            np.ndarray: Normalized data
        """
        if isinstance(data, pd.DataFrame):
            data = data.values
        
        # Normalize using saved scaler
        normalized_data = self.scaler.transform(data)
        
        return normalized_data
    
    def create_sliding_windows(self, data, overlap=0.5):
        """
        Create sliding windows from continuous data.
        
        Args:
            data (np.ndarray): Preprocessed sensor data (samples, features)
            overlap (float): Overlap ratio between windows
            
        Returns:
            np.ndarray: Windowed data (num_windows, features, sequence_length)
        """
        stride = int(self.sequence_length * (1 - overlap))
        windows = []
        
        for i in range(0, len(data) - self.sequence_length + 1, stride):
            window = data[i:i + self.sequence_length]
            windows.append(window.T)  # Transpose to (features, sequence_length)
        
        return np.array(windows)
    
    def predict_single_window(self, window):
        """
        Predict workout type for a single window.
        
        Args:
            window (np.ndarray): Single window of shape (features, sequence_length)
            
        Returns:
            dict: Prediction results
        """
        # Convert to tensor and add batch dimension
        window_tensor = torch.FloatTensor(window).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(window_tensor)
            probabilities = F.softmax(logits, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted_class].item()
        
        predicted_label = self.label_mapping[predicted_class]
        
        # Get top 3 predictions
        top3_probs, top3_indices = torch.topk(probabilities[0], min(3, self.num_classes))
        top3_predictions = [
            {
                'label': self.label_mapping[idx.item()],
                'probability': prob.item()
            }
            for prob, idx in zip(top3_probs, top3_indices)
        ]
        
        return {
            'predicted_label': predicted_label,
            'predicted_class': predicted_class,
            'confidence': confidence,
            'top3_predictions': top3_predictions,
            'all_probabilities': {
                self.label_mapping[i]: probabilities[0, i].item()
                for i in range(self.num_classes)
            }
        }
    
    def predict_sequence(self, data, overlap=0.5, aggregate=True):
        """
        Predict workout types for a sequence of data.
        
        Args:
            data (np.ndarray or pd.DataFrame): Raw sensor data
            overlap (float): Overlap ratio between windows
            aggregate (bool): Whether to aggregate predictions
            
        Returns:
            dict or list: Prediction results
        """
        # Preprocess data
        preprocessed_data = self.preprocess_data(data)
        
        # Create sliding windows
        windows = self.create_sliding_windows(preprocessed_data, overlap)
        
        if len(windows) == 0:
            raise ValueError(f"Input data too short. Need at least {self.sequence_length} samples.")
        
        print(f"Processing {len(windows)} windows...")
        
        # Predict for each window
        predictions = []
        for window in windows:
            pred = self.predict_single_window(window)
            predictions.append(pred)
        
        if not aggregate:
            return predictions
        
        # Aggregate predictions (majority voting)
        predicted_classes = [p['predicted_class'] for p in predictions]
        unique_classes, counts = np.unique(predicted_classes, return_counts=True)
        
        # Most common prediction
        most_common_idx = np.argmax(counts)
        most_common_class = unique_classes[most_common_idx]
        most_common_label = self.label_mapping[most_common_class]
        confidence = counts[most_common_idx] / len(predictions)
        
        # Calculate average probabilities
        avg_probabilities = {}
        for i in range(self.num_classes):
            label = self.label_mapping[i]
            avg_prob = np.mean([p['all_probabilities'][label] for p in predictions])
            avg_probabilities[label] = avg_prob
        
        return {
            'predicted_label': most_common_label,
            'predicted_class': int(most_common_class),
            'confidence': float(confidence),
            'num_windows': len(windows),
            'average_probabilities': avg_probabilities,
            'individual_predictions': predictions
        }
    
    def predict_from_csv(self, csv_path, feature_columns=None, overlap=0.5, aggregate=True):
        """
        Predict from CSV file.
        
        Args:
            csv_path (str): Path to CSV file
            feature_columns (list): List of feature column names
            overlap (float): Overlap ratio between windows
            aggregate (bool): Whether to aggregate predictions
            
        Returns:
            dict or list: Prediction results
        """
        # Read CSV
        df = pd.read_csv(csv_path)
        
        if feature_columns is None:
            feature_columns = [
                'gyro_x', 'gyro_y', 'gyro_z',
                'acc_x', 'acc_y', 'acc_z',
                'mag_x', 'mag_y', 'mag_z'
            ]
        
        # Check if all required columns exist
        missing_cols = [col for col in feature_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns in CSV: {missing_cols}")
        
        data = df[feature_columns].values
        
        return self.predict_sequence(data, overlap, aggregate)
    
    def predict_realtime(self, sensor_buffer):
        """
        Predict from a real-time sensor data buffer.
        
        Args:
            sensor_buffer (np.ndarray): Buffer of recent sensor readings (sequence_length, 9)
            
        Returns:
            dict: Prediction results
        """
        if len(sensor_buffer) < self.sequence_length:
            raise ValueError(f"Buffer too short. Need at least {self.sequence_length} samples.")
        
        # Take the most recent window
        recent_data = sensor_buffer[-self.sequence_length:]
        
        # Preprocess
        preprocessed = self.preprocess_data(recent_data)
        
        # Transpose to (features, sequence_length)
        window = preprocessed.T
        
        return self.predict_single_window(window)


def main(args):
    """Main inference function."""
    print("=" * 80)
    print("Workout Classification - Inference")
    print("=" * 80)
    
    # Initialize predictor
    predictor = WorkoutPredictor(
        model_path=args.model_path,
        model_dir=args.model_dir
    )
    
    # Make predictions
    if args.input_csv:
        print(f"\nLoading data from {args.input_csv}...")
        results = predictor.predict_from_csv(
            csv_path=args.input_csv,
            overlap=args.overlap,
            aggregate=args.aggregate
        )
        
        # Print results
        print("\n" + "=" * 80)
        print("PREDICTION RESULTS")
        print("=" * 80)
        
        if args.aggregate:
            print(f"\nPredicted Workout: {results['predicted_label']}")
            print(f"Confidence: {results['confidence'] * 100:.2f}%")
            print(f"Number of Windows Analyzed: {results['num_windows']}")
            
            print("\nAverage Probabilities:")
            sorted_probs = sorted(results['average_probabilities'].items(), 
                                 key=lambda x: x[1], reverse=True)
            for label, prob in sorted_probs:
                print(f"  {label:20s}: {prob * 100:6.2f}%")
            
            # Save results (auto-generate filename if not provided)
            output_file = args.output if args.output else 'prediction_result.json'
            with open(output_file, 'w') as f:
                # Only save predicted label and confidence
                results_clean = {
                    'predicted_label': results['predicted_label'],
                    'confidence': float(results['confidence'])
                }
                json.dump(results_clean, f, indent=4)
            print(f"\nResults saved to {output_file}")
        else:
            print(f"\nTotal predictions: {len(results)}")
            for i, pred in enumerate(results[:5]):  # Show first 5
                print(f"\nWindow {i + 1}:")
                print(f"  Predicted: {pred['predicted_label']}")
                print(f"  Confidence: {pred['confidence'] * 100:.2f}%")
            
            if len(results) > 5:
                print(f"\n... and {len(results) - 5} more predictions")
            
            # Save results (auto-generate filename if not provided)
            output_file = args.output if args.output else 'prediction_results.json'
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=4)
            print(f"\nResults saved to {output_file}")
    
    else:
        print("\nNo input data provided. Use --input_csv to specify input file.")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Workout Classification Inference')
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint (.pth file)')
    parser.add_argument('--model_dir', type=str, default='./models',
                       help='Directory containing preprocessing artifacts')
    parser.add_argument('--input_csv', type=str,
                       help='Path to input CSV file with sensor data')
    parser.add_argument('--overlap', type=float, default=0.5,
                       help='Overlap ratio between windows (0.0 to 1.0)')
    parser.add_argument('--aggregate', action='store_true',
                       help='Aggregate predictions across all windows')
    parser.add_argument('--output', type=str,
                       help='Path to save prediction results (JSON)')
    
    args = parser.parse_args()
    
    main(args)
