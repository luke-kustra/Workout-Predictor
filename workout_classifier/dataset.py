"""
Dataset and data loading utilities for workout classification.
Handles sensor data preprocessing and batching.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import json


class WorkoutDataset(Dataset):
    """
    PyTorch Dataset for workout sensor data.
    
    Expected data format:
    - CSV file with columns: gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z, mag_x, mag_y, mag_z, label
    - Or numpy arrays for features and labels
    
    Args:
        data (np.ndarray or pd.DataFrame): Sensor data
        labels (np.ndarray or pd.Series): Workout labels
        sequence_length (int): Length of each sequence window
        overlap (float): Overlap ratio between windows (0.0 to 1.0)
        scaler (StandardScaler): Pre-fitted scaler for normalization
        label_encoder (LabelEncoder): Pre-fitted label encoder
    """
    
    def __init__(self, data, labels, sequence_length=128, overlap=0.5, 
                 scaler=None, label_encoder=None):
        self.sequence_length = sequence_length
        self.overlap = overlap
        self.stride = int(sequence_length * (1 - overlap))
        
        # Convert to numpy arrays if needed
        if isinstance(data, pd.DataFrame):
            data = data.values
        if isinstance(labels, pd.Series):
            labels = labels.values
            
        # Encode labels
        if label_encoder is None:
            self.label_encoder = LabelEncoder()
            labels = self.label_encoder.fit_transform(labels)
        else:
            self.label_encoder = label_encoder
            labels = self.label_encoder.transform(labels)
        
        # Normalize data
        if scaler is None:
            self.scaler = StandardScaler()
            data = self.scaler.fit_transform(data)
        else:
            self.scaler = scaler
            data = self.scaler.transform(data)
        
        # Create sliding windows
        self.sequences, self.sequence_labels = self._create_sequences(data, labels)
        
    def _create_sequences(self, data, labels):
        """Create sliding window sequences from continuous data."""
        sequences = []
        sequence_labels = []
        
        # Create windows with stride
        for i in range(0, len(data) - self.sequence_length + 1, self.stride):
            window = data[i:i + self.sequence_length]
            # Use the most common label in the window (majority vote)
            label = np.bincount(labels[i:i + self.sequence_length].astype(int)).argmax()
            
            sequences.append(window)
            sequence_labels.append(label)
        
        sequences = np.array(sequences)
        sequence_labels = np.array(sequence_labels)
        
        return sequences, sequence_labels
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        # Get sequence and transpose to (channels, sequence_length)
        sequence = self.sequences[idx].T  # Shape: (9, sequence_length)
        label = self.sequence_labels[idx]
        
        # Convert to tensors
        sequence = torch.FloatTensor(sequence)
        label = torch.LongTensor([label])[0]
        
        return sequence, label
    
    def get_label_mapping(self):
        """Return the mapping from encoded labels to original labels."""
        return {i: label for i, label in enumerate(self.label_encoder.classes_)}


def load_csv_data(csv_path, feature_columns=None):
    """
    Load workout data from CSV file.
    
    Args:
        csv_path (str): Path to CSV file
        feature_columns (list): List of feature column names. If None, uses default sensor columns.
        
    Returns:
        tuple: (features_df, labels_series)
    """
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
    
    if 'label' not in df.columns:
        raise ValueError("CSV must contain a 'label' column")
    
    features = df[feature_columns]
    labels = df['label']
    
    return features, labels


def create_dataloaders(data, labels, batch_size=32, sequence_length=128, 
                      overlap=0.5, test_size=0.2, val_size=0.1, 
                      num_workers=0, random_state=42):
    """
    Create train, validation, and test dataloaders.
    
    Args:
        data: Input features
        labels: Target labels
        batch_size (int): Batch size for training
        sequence_length (int): Length of sequence windows
        overlap (float): Overlap ratio between windows
        test_size (float): Proportion of data for testing
        val_size (float): Proportion of training data for validation
        num_workers (int): Number of workers for data loading
        random_state (int): Random seed for reproducibility
        
    Returns:
        dict: Dictionary containing train, val, test dataloaders and metadata
    """
    # Convert to numpy if needed
    if isinstance(data, pd.DataFrame):
        data = data.values
    if isinstance(labels, pd.Series):
        labels = labels.values
    
    # Split into train+val and test.
    # NOTE: This splits at the raw sample level. For real temporal sensor data,
    # this can cause leakage because overlapping windows from the same recording
    # session may span the split boundary. For proper evaluation on real data,
    # split by recording session (subject/trial ID) before windowing instead.
    X_temp, X_test, y_temp, y_test = train_test_split(
        data, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    
    # Split train into train and validation
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
    )
    
    print(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    # Create and fit scaler and label encoder on training data only
    scaler = StandardScaler()
    label_encoder = LabelEncoder()
    
    # Fit on training data
    scaler.fit(X_train)
    label_encoder.fit(y_train)
    
    # Create datasets
    train_dataset = WorkoutDataset(
        X_train, y_train, sequence_length=sequence_length, overlap=overlap,
        scaler=scaler, label_encoder=label_encoder
    )
    
    val_dataset = WorkoutDataset(
        X_val, y_val, sequence_length=sequence_length, overlap=overlap,
        scaler=scaler, label_encoder=label_encoder
    )
    
    test_dataset = WorkoutDataset(
        X_test, y_test, sequence_length=sequence_length, overlap=overlap,
        scaler=scaler, label_encoder=label_encoder
    )
    
    # Create dataloaders
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    
    label_mapping = train_dataset.get_label_mapping()
    
    print(f"Sequence windows: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    print(f"Number of classes: {len(label_mapping)}")
    print(f"Classes: {list(label_mapping.values())}")
    
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'scaler': scaler,
        'label_encoder': label_encoder,
        'label_mapping': label_mapping,
        'num_classes': len(label_mapping)
    }


def save_preprocessing_artifacts(scaler, label_encoder, label_mapping, save_dir='./models'):
    """
    Save preprocessing artifacts for inference.
    
    Args:
        scaler: Fitted StandardScaler
        label_encoder: Fitted LabelEncoder
        label_mapping: Dictionary mapping indices to labels
        save_dir: Directory to save artifacts
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Save scaler parameters
    scaler_params = {
        'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist(),
        'var': scaler.var_.tolist()
    }
    with open(os.path.join(save_dir, 'scaler_params.json'), 'w') as f:
        json.dump(scaler_params, f, indent=4)
    
    # Save label mapping
    with open(os.path.join(save_dir, 'label_mapping.json'), 'w') as f:
        json.dump(label_mapping, f, indent=4)
    
    print(f"Preprocessing artifacts saved to {save_dir}")


def load_preprocessing_artifacts(save_dir='./models'):
    """
    Load preprocessing artifacts for inference.
    
    Args:
        save_dir: Directory containing saved artifacts
        
    Returns:
        tuple: (scaler, label_mapping)
    """
    # Load scaler parameters
    with open(os.path.join(save_dir, 'scaler_params.json'), 'r') as f:
        scaler_params = json.load(f)
    
    scaler = StandardScaler()
    scaler.mean_ = np.array(scaler_params['mean'])
    scaler.scale_ = np.array(scaler_params['scale'])
    scaler.var_ = np.array(scaler_params['var'])
    
    # Load label mapping
    with open(os.path.join(save_dir, 'label_mapping.json'), 'r') as f:
        label_mapping = json.load(f)
    
    # Convert keys back to integers
    label_mapping = {int(k): v for k, v in label_mapping.items()}
    
    return scaler, label_mapping


if __name__ == "__main__":
    # Example usage with synthetic data
    print("Creating synthetic workout data for demonstration...")
    
    # Generate synthetic data
    num_samples = 10000
    num_features = 9
    
    # Simulate sensor data
    data = np.random.randn(num_samples, num_features)
    
    # Create 5 different workout types
    workout_types = ['Squat', 'Pushup', 'Running', 'Jumping', 'Bicep_Curl']
    labels = np.random.choice(workout_types, size=num_samples)
    
    print(f"Generated {num_samples} samples with {num_features} features")
    print(f"Workout types: {workout_types}")
    
    # Create dataloaders
    dataloaders = create_dataloaders(
        data, labels, 
        batch_size=32,
        sequence_length=128,
        overlap=0.5,
        test_size=0.2,
        val_size=0.1
    )
    
    # Test batch loading
    print("\nTesting batch loading...")
    for batch_idx, (sequences, batch_labels) in enumerate(dataloaders['train_loader']):
        print(f"Batch {batch_idx}: sequences shape={sequences.shape}, labels shape={batch_labels.shape}")
        if batch_idx == 2:  # Only show first 3 batches
            break
    
    # Save preprocessing artifacts
    save_preprocessing_artifacts(
        dataloaders['scaler'],
        dataloaders['label_encoder'],
        dataloaders['label_mapping']
    )
