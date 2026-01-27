import json
import pickle
import os
import pandas as pd
import numpy as np
from rep_completed_data_processor import RepDataProcessor


class RepPredictor:
    """Make predictions for rep completion."""
    
    def __init__(self, model_path, scaler_path):
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        self.sensor_cols = ['Ax', 'Ay', 'Az', 'Gx', 'Gy', 'Gz']
    
    def predict(self, csv_path):
        """
        Predict rep completion for all tasks in CSV.
        Returns results grouped by ExerciseName.
        """
        df = pd.read_csv(csv_path)
        predictions = {}
        
        for (task_id, exercise), group in df.groupby(['TaskId', 'ExerciseName']):
            features = self._extract_features(group)
            features_scaled = self.scaler.transform([features])[0]
            
            prediction = self.model.predict([features_scaled])[0]
            probability = self.model.predict_proba([features_scaled])[0]
            
            if exercise not in predictions:
                predictions[exercise] = []
            
            predictions[exercise].append({
                'TaskId': int(task_id),
                'ExerciseName': exercise,
                'rep_completed': bool(prediction),
                'confidence': float(max(probability))
            })
        
        return predictions
    
    def _extract_features(self, group_df):
        """Extract statistical features from sensor data."""
        features = []
        
        for col in self.sensor_cols:
            data = group_df[col].values
            features.extend([
                np.mean(data),
                np.std(data),
                np.min(data),
                np.max(data),
                np.median(data),
                np.ptp(data),
            ])
        
        return np.array(features)
    
    def save_predictions(self, predictions, output_path):
        """Save predictions to JSON file."""
        output = {
            'predictions': predictions,
            'summary': {
                'total_exercises': len(predictions),
                'exercises': {}
            }
        }
        
        # Add summary stats per exercise
        for exercise, results in predictions.items():
            completed = sum(1 for r in results if r['rep_completed'])
            output['summary']['exercises'][exercise] = {
                'total_reps': len(results),
                'completed': completed,
                'not_completed': len(results) - completed,
                'completion_rate': round(completed / len(results), 4)
            }
        
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)
        
        print(f"Predictions saved to {output_path}")
        return output


def predict(csv_path, model_dir='models', output_file='rep_predictions.json'):
    """Main prediction function."""
    model_path = os.path.join(model_dir, 'rep_completion_model.pkl')
    scaler_path = os.path.join(model_dir, 'rep_scaler.pkl')
    
    print("Loading model and scaler...")
    predictor = RepPredictor(model_path, scaler_path)
    
    print("Making predictions...")
    predictions = predictor.predict(csv_path)
    
    predictor.save_predictions(predictions, output_file)
    
    return predictions


if __name__ == "__main__":
    csv_path = 'workouts_multiclass.csv'
    output_file = 'rep_predictions.json'
    predict(csv_path, 'models', output_file)
