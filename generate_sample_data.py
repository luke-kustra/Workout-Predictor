"""
Generate synthetic workout data for testing and demonstration.
"""

import numpy as np
import pandas as pd
import argparse
import os


def generate_sensor_pattern(num_samples, pattern_type, noise_level=0.1):
    """
    Generate synthetic sensor data with specific patterns for different workouts.
    
    Args:
        num_samples (int): Number of samples to generate
        pattern_type (str): Type of workout pattern
        noise_level (float): Amount of random noise to add
        
    Returns:
        np.ndarray: Sensor data (num_samples, 9)
    """
    t = np.linspace(0, 10, num_samples)
    data = np.zeros((num_samples, 9))
    
    if pattern_type == 'Squat':
        # Squat: Periodic up-down motion in accelerometer Y and Z
        data[:, 3] = 1.0 + 0.5 * np.sin(2 * np.pi * 0.5 * t)  # acc_x
        data[:, 4] = 0.5 * np.sin(2 * np.pi * 0.5 * t + np.pi/4)  # acc_y
        data[:, 5] = 9.8 + 2.0 * np.sin(2 * np.pi * 0.5 * t)  # acc_z (gravity + motion)
        data[:, 1] = 0.3 * np.sin(2 * np.pi * 0.5 * t)  # gyro_y
        
    elif pattern_type == 'Pushup':
        # Pushup: Forward-backward motion with rotation
        data[:, 3] = 0.8 * np.sin(2 * np.pi * 0.6 * t)  # acc_x
        data[:, 4] = 1.5 * np.sin(2 * np.pi * 0.6 * t + np.pi/2)  # acc_y
        data[:, 5] = 9.8 + 1.0 * np.cos(2 * np.pi * 0.6 * t)  # acc_z
        data[:, 0] = 0.5 * np.sin(2 * np.pi * 0.6 * t)  # gyro_x
        data[:, 1] = 0.4 * np.cos(2 * np.pi * 0.6 * t)  # gyro_y
        
    elif pattern_type == 'Running':
        # Running: Fast periodic motion in all axes
        data[:, 3] = 2.0 * np.sin(2 * np.pi * 2.0 * t)  # acc_x
        data[:, 4] = 1.5 * np.sin(2 * np.pi * 2.0 * t + np.pi/3)  # acc_y
        data[:, 5] = 9.8 + 3.0 * np.sin(2 * np.pi * 2.0 * t + np.pi/6)  # acc_z
        data[:, 0] = 0.8 * np.sin(2 * np.pi * 2.0 * t)  # gyro_x
        data[:, 1] = 0.6 * np.sin(2 * np.pi * 2.0 * t + np.pi/4)  # gyro_y
        data[:, 2] = 0.4 * np.sin(2 * np.pi * 2.0 * t + np.pi/2)  # gyro_z
        
    elif pattern_type == 'Jumping':
        # Jumping: Strong vertical acceleration bursts
        jumps = np.sin(2 * np.pi * 0.8 * t)
        data[:, 3] = 0.5 * jumps  # acc_x
        data[:, 4] = 0.3 * jumps  # acc_y
        data[:, 5] = 9.8 + 5.0 * np.abs(jumps)  # acc_z (strong vertical)
        data[:, 2] = 0.6 * np.sin(2 * np.pi * 0.8 * t + np.pi/4)  # gyro_z
        
    elif pattern_type == 'Bicep_Curl':
        # Bicep curl: Smooth periodic motion primarily in one direction
        data[:, 3] = 0.3 * np.sin(2 * np.pi * 0.4 * t)  # acc_x
        data[:, 4] = 1.2 * np.sin(2 * np.pi * 0.4 * t)  # acc_y
        data[:, 5] = 9.8 + 0.5 * np.sin(2 * np.pi * 0.4 * t)  # acc_z
        data[:, 0] = 0.7 * np.sin(2 * np.pi * 0.4 * t)  # gyro_x
        data[:, 6] = 0.2 * np.sin(2 * np.pi * 0.4 * t)  # mag_x
        
    elif pattern_type == 'Plank':
        # Plank: Minimal motion, mostly static with small tremors
        data[:, 5] = 9.8  # acc_z (gravity)
        data[:, 3] = 0.1 * np.random.randn(num_samples)  # Small tremors
        data[:, 4] = 0.1 * np.random.randn(num_samples)
        
    elif pattern_type == 'Burpee':
        # Burpee: Complex pattern combining multiple movements
        phase = (t % 2.5) / 2.5  # Repeating cycle
        data[:, 3] = 2.5 * np.sin(2 * np.pi * phase * 3)  # acc_x
        data[:, 4] = 2.0 * np.sin(2 * np.pi * phase * 3 + np.pi/3)  # acc_y
        data[:, 5] = 9.8 + 4.0 * np.abs(np.sin(2 * np.pi * phase * 2))  # acc_z
        data[:, 0] = 1.0 * np.sin(2 * np.pi * phase * 3)  # gyro_x
        data[:, 1] = 0.8 * np.sin(2 * np.pi * phase * 3 + np.pi/4)  # gyro_y
        
    elif pattern_type == 'Lunges':
        # Lunges: Alternating leg motion
        data[:, 3] = 1.5 * np.sin(2 * np.pi * 0.7 * t)  # acc_x
        data[:, 4] = 1.8 * np.sin(2 * np.pi * 0.7 * t + np.pi/2)  # acc_y
        data[:, 5] = 9.8 + 2.5 * np.abs(np.sin(2 * np.pi * 0.7 * t))  # acc_z
        data[:, 1] = 0.6 * np.sin(2 * np.pi * 0.7 * t)  # gyro_y
        
    elif pattern_type == 'Situp':
        # Situp: Core rotation and flexion
        data[:, 3] = 0.6 * np.sin(2 * np.pi * 0.5 * t)  # acc_x
        data[:, 4] = 1.3 * np.sin(2 * np.pi * 0.5 * t + np.pi/3)  # acc_y
        data[:, 5] = 9.8 + 1.5 * np.cos(2 * np.pi * 0.5 * t)  # acc_z
        data[:, 0] = 0.8 * np.sin(2 * np.pi * 0.5 * t)  # gyro_x
        data[:, 1] = 0.5 * np.sin(2 * np.pi * 0.5 * t + np.pi/2)  # gyro_y
        
    elif pattern_type == 'Rowing':
        # Rowing: Back-and-forth pulling motion
        data[:, 3] = 1.8 * np.sin(2 * np.pi * 0.8 * t)  # acc_x
        data[:, 4] = 0.8 * np.sin(2 * np.pi * 0.8 * t + np.pi)  # acc_y
        data[:, 5] = 9.8 + 0.6 * np.sin(2 * np.pi * 0.8 * t)  # acc_z
        data[:, 0] = 0.4 * np.sin(2 * np.pi * 0.8 * t)  # gyro_x
        data[:, 2] = 0.3 * np.sin(2 * np.pi * 0.8 * t + np.pi/3)  # gyro_z
    
    # Add magnetometer baseline (earth's magnetic field)
    data[:, 6:9] = np.array([25.0, 10.0, 40.0])  # Typical values in μT
    
    # Add random noise
    noise = np.random.randn(*data.shape) * noise_level
    data += noise
    
    return data


def generate_workout_dataset(num_samples_per_workout=5000, output_path='./data/workout_data.csv'):
    """
    Generate a complete synthetic workout dataset.
    
    Args:
        num_samples_per_workout (int): Number of samples per workout type
        output_path (str): Path to save the CSV file
    """
    workout_types = [
        'Squat', 'Pushup', 'Running', 'Jumping', 'Bicep_Curl',
        'Plank', 'Burpee', 'Lunges', 'Situp', 'Rowing'
    ]
    
    all_data = []
    all_labels = []
    
    print("Generating synthetic workout data...")
    print(f"Workout types: {workout_types}")
    print(f"Samples per workout: {num_samples_per_workout}")
    
    for workout in workout_types:
        print(f"  Generating {workout}...")
        data = generate_sensor_pattern(num_samples_per_workout, workout)
        labels = [workout] * num_samples_per_workout
        
        all_data.append(data)
        all_labels.extend(labels)
    
    # Concatenate all data
    all_data = np.vstack(all_data)
    
    # Create DataFrame
    df = pd.DataFrame(all_data, columns=[
        'gyro_x', 'gyro_y', 'gyro_z',
        'acc_x', 'acc_y', 'acc_z',
        'mag_x', 'mag_y', 'mag_z'
    ])
    df['label'] = all_labels
    
    # Shuffle the data
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    print(f"\nDataset generated successfully!")
    print(f"Total samples: {len(df)}")
    print(f"Saved to: {output_path}")
    print(f"\nDataset shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nLabel distribution:")
    print(df['label'].value_counts().sort_index())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate synthetic workout data')
    parser.add_argument('--num_samples', type=int, default=5000,
                       help='Number of samples per workout type')
    parser.add_argument('--output', type=str, default='./data/workout_data.csv',
                       help='Output CSV file path')
    
    args = parser.parse_args()
    
    generate_workout_dataset(
        num_samples_per_workout=args.num_samples,
        output_path=args.output
    )
