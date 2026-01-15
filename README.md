# Workout Classification with 1D CNN

## Introduction

This project implements a **1D Convolutional Neural Network (CNN)** using PyTorch to classify different workout types based on real-time sensor data. The motivation behind this project is to enable automatic workout recognition from inertial measurement units (IMU) sensors, combining gyroscope, accelerometer, and magnetometer readings (9 features total) to achieve accurate classification across 10 different workout types.

### Objectives

- Build a deep learning model that can accurately classify workout types from sensor data
- Create a complete machine learning pipeline from data generation to inference
- Provide tools for training, evaluation, and real-time prediction
- Support integration with fitness and health monitoring applications

### Supported Workout Types

The model can classify 10 different workout types:
- Squat
- Pushup
- Running
- Jumping
- Bicep Curl
- Plank
- Burpee
- Lunges
- Situp
- Rowing

---

## Getting Started

### Installation Process

#### Prerequisites

- Python 3.8 or higher
- pip package manager
- Windows, macOS, or Linux

#### Step-by-Step Installation

1. **Navigate to the project directory:**
   ```powershell
   cd c:\Users\luke0\Dashbeast_AI_v2
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Verify Installation:**
   ```powershell
   python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
   ```

### Software Dependencies

All required packages are listed in `requirements.txt`:

- **torch** ≥ 2.0.0: Deep learning framework
- **numpy** ≥ 1.24.0: Numerical computations
- **pandas** ≥ 2.0.0: Data manipulation
- **scikit-learn** ≥ 1.3.0: Preprocessing and metrics
- **matplotlib** ≥ 3.7.0: Plotting and visualization
- **seaborn** ≥ 0.12.0: Statistical visualizations

### Latest Releases

The trained models are available in the `models/` directory with various accuracy levels. Check the filename for the accuracy of each model:
- `best_model_accXX.XX.pth`: Models trained with different random seeds
- `final_model.pth`: The final trained model

### Project Structure

```
Dashbeast_AI_v2/
├── workout_classifier/              # Main package
│   ├── __init__.py                  # Package initialization
│   ├── model.py                     # 1D CNN model architecture
│   └── dataset.py                   # Data loading and preprocessing
├── data/                            # Data directory
│   └── workout_data.csv             # Training data (generated or provided)
├── models/                          # Trained models and artifacts
│   ├── best_model_accXX.XX.pth      # Best trained model
│   ├── final_model.pth              # Final model checkpoint
│   ├── scaler_params.json           # Normalization parameters
│   ├── label_mapping.json           # Label encoding mapping
│   ├── training_history.json        # Training metrics per epoch
│   ├── training_history.png         # Training curves
│   ├── confusion_matrix.png         # Confusion matrix visualization
│   └── classification_report.txt    # Detailed performance metrics
├── train.py                         # Training script
├── predict.py                       # Inference script
├── generate_sample_data.py          # Synthetic data generator
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

### Data Format

Your input data should be in CSV format with the following columns:

| Column  | Description                    | Unit        |
|---------|--------------------------------|-------------|
| gyro_x  | Gyroscope X-axis              | rad/s or °/s|
| gyro_y  | Gyroscope Y-axis              | rad/s or °/s|
| gyro_z  | Gyroscope Z-axis              | rad/s or °/s|
| acc_x   | Accelerometer X-axis          | m/s² or g   |
| acc_y   | Accelerometer Y-axis          | m/s² or g   |
| acc_z   | Accelerometer Z-axis          | m/s² or g   |
| mag_x   | Magnetometer X-axis           | μT          |
| mag_y   | Magnetometer Y-axis           | μT          |
| mag_z   | Magnetometer Z-axis           | μT          |
| label   | Workout type (string)         | -           |

**Example CSV:**

```csv
gyro_x,gyro_y,gyro_z,acc_x,acc_y,acc_z,mag_x,mag_y,mag_z,label
0.12,0.05,-0.03,1.2,0.8,9.8,25.1,10.3,40.2,Squat
0.15,0.08,-0.02,1.5,0.9,9.9,25.0,10.2,40.1,Squat
```

### API References

#### Quick Start: Training and Inference

**1. Generate Sample Data:**
```powershell
python generate_sample_data.py --num_samples 5000 --output ./data/workout_data.csv
```

**2. Train the Model:**
```powershell
python train.py --data_path ./data/workout_data.csv
```

**3. Make Predictions:**
```powershell
python predict.py `
  --model_path ./models/best_model_acc95.00.pth `
  --input_csv ./data/test_workout.csv `
  --aggregate
```

---

## Build and Test

### Training the Model

#### Basic Training

```powershell
python train.py --data_path ./data/workout_data.csv
```

#### Advanced Training with Custom Parameters

```powershell
python train.py `
  --data_path ./data/workout_data.csv `
  --epochs 100 `
  --batch_size 64 `
  --lr 0.001 `
  --sequence_length 128 `
  --overlap 0.5 `
  --dropout 0.5 `
  --model_dir ./models `
  --patience 10
```

#### Training Parameters

| Parameter          | Description                              | Default |
|-------------------|------------------------------------------|---------|
| `--data_path`     | Path to CSV training data (required)     | -       |
| `--epochs`        | Number of training epochs                | 100     |
| `--batch_size`    | Batch size for training                  | 32      |
| `--lr`            | Learning rate                            | 0.001   |
| `--sequence_length`| Length of time window (samples)         | 128     |
| `--overlap`       | Window overlap ratio (0.0-1.0)          | 0.5     |
| `--dropout`       | Dropout rate for regularization          | 0.5     |
| `--weight_decay`  | L2 regularization weight decay          | 1e-5    |
| `--test_size`     | Test set proportion                      | 0.2     |
| `--val_size`      | Validation set proportion                | 0.1     |
| `--patience`      | Early stopping patience (epochs)         | 10      |
| `--model_dir`     | Directory to save models                 | ./models|
| `--num_workers`   | Data loading workers                     | 0       |
| `--seed`          | Random seed for reproducibility          | 42      |

#### What Happens During Training

1. **Data Loading**: Reads CSV and splits into train/val/test sets
2. **Preprocessing**: Normalizes data and creates sliding windows
3. **Model Training**: Trains for specified epochs with validation
4. **Model Saving**: Saves best model based on validation accuracy
5. **Evaluation**: Tests on held-out test set
6. **Visualization**: Generates training curves and confusion matrix

#### Training Outputs

After training, you'll find in the `./models/` directory:
- `best_model_accXX.XX.pth`: Best model checkpoint
- `final_model.pth`: Final model state
- `scaler_params.json`: Data normalization parameters
- `label_mapping.json`: Label encoder mappings
- `training_history.json`: Training metrics per epoch
- `training_history.png`: Training/validation curves
- `confusion_matrix.png`: Model confusion matrix
- `classification_report.txt`: Detailed performance metrics

### Making Predictions

After training, use your trained model to make predictions on new workout data.

#### Required Files

The prediction script automatically loads these files from `./models/`:
- `best_model_accXX.XX.pth` - The trained model weights
- `scaler_params.json` - Data normalization parameters
- `label_mapping.json` - Workout class names

#### Basic Prediction Command

```powershell
python predict.py `
  --model_path ./models/best_model_acc28.57.pth `
  --input_csv ./data/test_squat.csv `
  --aggregate
```

Replace `28.57` with your actual model's accuracy (check `./models/` for available models).

#### Prediction Parameters

| Parameter      | Description                              | Default  |
|---------------|------------------------------------------|----------|
| `--model_path`| Path to trained model (required)         | -        |
| `--model_dir` | Directory with preprocessing artifacts   | ./models |
| `--input_csv` | Path to input CSV file (required)        | -        |
| `--aggregate` | Combine all predictions into one result  | False    |
| `--overlap`   | Window overlap for predictions           | 0.5      |
| `--output`    | Save predictions to JSON file            | -        |

#### Aggregated Prediction (Single Result)

Analyzes the entire CSV file and returns one prediction:

```powershell
python predict.py `
  --model_path ./models/best_model_acc28.57.pth `
  --input_csv ./data/test_squat.csv `
  --aggregate `
  --output ./prediction_result.json
```

**Output Example:**
```
Predicted Workout: Squat
Confidence: 92.50%
Number of Windows Analyzed: 40

Average Probabilities:
  Squat               : 92.50%
  Pushup              : 4.20%
  Running             : 2.10%
  ...
```

#### Individual Window Predictions

Shows prediction for each time window separately:

```powershell
python predict.py `
  --model_path ./models/best_model_acc28.57.pth `
  --input_csv ./data/test_squat.csv `
  --output ./all_predictions.json
```

#### Input Data Format

Your CSV must have these columns:
```
gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z, mag_x, mag_y, mag_z, label
```

The `label` column can be empty for prediction-only data.

### Model Architecture

The model is a deep 1D CNN with the following structure:

```
Input: (batch_size, 9, 128)
  ↓
Conv1D(9→64, kernel=5) + BatchNorm + ReLU + MaxPool(2)
  ↓
Conv1D(64→128, kernel=5) + BatchNorm + ReLU + MaxPool(2)
  ↓
Conv1D(128→256, kernel=3) + BatchNorm + ReLU + MaxPool(2)
  ↓
Conv1D(256→256, kernel=3) + BatchNorm + ReLU + MaxPool(2)
  ↓
Flatten
  ↓
FC(512) + ReLU + Dropout(0.5)
  ↓
FC(256) + ReLU + Dropout(0.5)
  ↓
FC(num_classes)
  ↓
Output: (batch_size, num_classes)
```

**Key Features:**
- 4 Convolutional Blocks: Extract hierarchical features from sensor data
- Batch Normalization: Stabilizes training and improves convergence
- Max Pooling: Reduces dimensionality and provides translation invariance
- Dropout Regularization: Prevents overfitting
- Fully Connected Layers: Maps features to workout classifications

### Running Tests

#### Complete End-to-End Workflow

```powershell
# Step 1: Generate synthetic data
python generate_sample_data.py --num_samples 5000 --output ./data/workout_data.csv

# Step 2: Train the model
python train.py `
  --data_path ./data/workout_data.csv `
  --epochs 50 `
  --batch_size 64 `
  --lr 0.001 `
  --patience 10

# Step 3: Make predictions
python predict.py `
  --model_path ./models/best_model_acc95.00.pth `
  --input_csv ./data/workout_data.csv `
  --aggregate `
  --output ./predictions.json

# Step 4: View results
cat ./predictions.json
cat ./models/classification_report.txt
```

#### Verification Checks

Check if GPU is available:
```powershell
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

View saved models:
```powershell
ls ./models/*.pth
```

---

## Contribute

We welcome contributions to improve this project. Here are ways you can help:

### Adding New Workout Types

Edit `generate_sample_data.py` to add patterns for new workout types and update the workout classification list.

### Modifying the Model Architecture

The main model is defined in `workout_classifier/model.py`. You can:
- Adjust the number of convolutional layers
- Change kernel sizes and filter counts
- Modify dropout rates
- Add different pooling strategies

### Custom Data Preprocessing

Extend `workout_classifier/dataset.py` to:
- Add new data normalization techniques
- Implement different windowing strategies
- Handle additional sensor types

### Adding New Metrics

Enhance `train.py` to:
- Add new evaluation metrics
- Implement custom loss functions
- Track additional performance indicators

### Reporting Issues

If you find bugs or issues:
1. Check the Troubleshooting section below
2. Review error messages carefully
3. Document steps to reproduce the issue
4. Share relevant data and configuration

---

## Troubleshooting

### Common Issues and Solutions

#### Import Error: Module not found

**Error:** `ModuleNotFoundError: No module named 'workout_classifier'`

**Solution:**
```powershell
# Ensure you're in the project root directory
cd c:\Users\luke0\Dashbeast_AI_v2

# Add project to Python path temporarily
$env:PYTHONPATH = "c:\Users\luke0\Dashbeast_AI_v2"
```

#### CSV Column Mismatch

**Error:** `ValueError: Missing columns in CSV`

**Solution:** Ensure your CSV has all required columns:
```python
['gyro_x', 'gyro_y', 'gyro_z', 
 'acc_x', 'acc_y', 'acc_z', 
 'mag_x', 'mag_y', 'mag_z', 
 'label']
```

#### CUDA Out of Memory

**Error:** `RuntimeError: CUDA out of memory`

**Solution:** Reduce batch size:
```powershell
python train.py --data_path ./data/workout_data.csv --batch_size 16
```

#### Input Data Too Short

**Error:** `ValueError: Input data too short. Need at least 128 samples.`

**Solution:** Ensure your CSV has at least `sequence_length` rows (default: 128).

#### Model File Not Found

**Solution:** Check the exact filename in the models directory:
```powershell
ls ./models/*.pth
```

Then use the correct path:
```powershell
python predict.py --model_path ./models/best_model_acc95.23.pth --input_csv ./data/test.csv
```

---

## License

This project is provided as-is for educational and research purposes.

---

## Additional Resources

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [1D CNN for Time Series](https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html)
- [Sensor Data Analysis](https://en.wikipedia.org/wiki/Inertial_measurement_unit)

**Happy Training! 🚀💪**
