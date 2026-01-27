import os
import json
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from rep_completed_data_processor import RepDataProcessor


def train_rep_model(csv_path, output_dir='models'):
    """Train the rep completion classification model."""
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Load and process data
    print("Loading and processing data...")
    processor = RepDataProcessor(csv_path)
    X, y = processor.create_training_data()
    
    print(f"Total samples: {len(X)}")
    print(f"Rep completed (1): {sum(y)}")
    print(f"Rep not completed (0): {len(y) - sum(y)}")
    
    unique_classes = np.unique(y)
    if len(X) <= 1:
        print("Warning: Only one sample available; using it for both train and test.")
        X_train, X_test, y_train, y_test = X, X, y, y
    elif len(unique_classes) > 1:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=True
        )
    
    # Scale features
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    print("Training RandomForest model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n" + "="*50)
    print(f"Model Accuracy: {accuracy:.4f}")
    print("="*50)
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=['Not Completed', 'Completed'],
            zero_division=0,
        )
    )
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))
    
    # Save model
    print("\nSaving model...")
    model_path = os.path.join(output_dir, 'rep_completion_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Save scaler
    scaler_path = os.path.join(output_dir, 'rep_scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    # Save metadata
    processor.save_scaler_params(scaler, output_dir)
    
    metadata = {
        'model_type': 'RandomForestClassifier',
        'accuracy': float(accuracy),
        'n_estimators': 100,
        'max_depth': 15,
        'n_features': len(processor.get_feature_names()),
        'feature_names': processor.get_feature_names(),
        'classes': ['Not Completed', 'Completed'],
        'training_samples': len(X_train),
        'test_samples': len(X_test),
        'sensor_columns': ['Ax', 'Ay', 'Az', 'Gx', 'Gy', 'Gz']
    }
    
    metadata_path = os.path.join(output_dir, 'rep_model_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Model saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")
    print(f"Metadata saved to {metadata_path}")
    
    return model, scaler, processor


if __name__ == "__main__":
    csv_path = 'workouts_multiclass.csv'
    output_dir = 'models'
    train_rep_model(csv_path, output_dir)
