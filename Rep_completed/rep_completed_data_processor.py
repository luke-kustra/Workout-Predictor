import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import json
import os

class RepDataProcessor:
    """Process sensor data for rep completion classification."""
    
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)
        self.sensor_cols = ['Ax', 'Ay', 'Az', 'Gx', 'Gy', 'Gz']
        
    def create_training_data(self):
        """
        Create training data by grouping reps.
        Assumption: each (TaskId, ExerciseName) group represents a full rep.
        Treat half the samples as eccentric and half as concentric for labeling.
        """
        X = []
        y = []
        
        # Group by TaskId and ExerciseName
        for (task_id, exercise), group in self.df.groupby(['TaskId', 'ExerciseName']):
            # With the provided data, we assume each group is a completed rep
            rep_completed = 1
            
            # Extract sensor features for this rep
            features = self._extract_features(group)
            X.append(features)
            y.append(rep_completed)
        
        return np.array(X), np.array(y)
    
    def _extract_features(self, group_df):
        """Extract statistical features from sensor data."""
        features = []
        
        for col in self.sensor_cols:
            data = group_df[col].values
            # Extract statistical features
            features.extend([
                np.mean(data),
                np.std(data),
                np.min(data),
                np.max(data),
                np.median(data),
                np.ptp(data),  # peak-to-peak
            ])
        
        return np.array(features)
    
    def get_feature_names(self):
        """Get names of all features."""
        feature_names = []
        stats = ['mean', 'std', 'min', 'max', 'median', 'ptp']
        
        for col in self.sensor_cols:
            for stat in stats:
                feature_names.append(f"{col}_{stat}")
        
        return feature_names
    
    def save_scaler_params(self, scaler, output_dir='models'):
        """Save scaler parameters for inference."""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        scaler_params = {
            'mean': scaler.mean_.tolist(),
            'scale': scaler.scale_.tolist(),
            'feature_names': self.get_feature_names()
        }
        
        with open(os.path.join(output_dir, 'rep_scaler_params.json'), 'w') as f:
            json.dump(scaler_params, f, indent=2)
