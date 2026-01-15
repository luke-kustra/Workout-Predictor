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

#### Complete Training and Testing Workflow

**Step 1: Generate Training Data**

```powershell
python generate_sample_data.py --num_samples 5000 --output ./data/workout_data.csv
```

This creates a CSV file with 5,000 total samples (500 per workout type × 10 types).

**Step 2: Train the Model**

```powershell
python train.py --data_path ./data/workout_data.csv
```

The script will:
- Split data into train (70%), validation (10%), and test (20%)
- Train for 100 epochs by default
- Save the best model as `best_model_accXX.XX.pth`
- Display metrics: accuracy, loss, confusion matrix

To customize training:
```powershell
python train.py `
  --data_path ./data/workout_data.csv `
  --epochs 50 `
  --batch_size 64 `
  --lr 0.001
```

**Step 3: Check Your Trained Models**

```powershell
ls ./models/*.pth
```

You'll see files like:
```
best_model_acc82.50.pth
final_model.pth
```

**Step 4: Test the Model on New Data**

Make predictions on a test CSV file (e.g., squat data):

```powershell
python predict.py `
  --model_path ./models/best_model_acc82.50.pth `
  --input_csv ./data/test_squat.csv `
  --aggregate
```

**Output:**
```
Predicted Workout: Squat
Confidence: 92.50%
Number of Windows Analyzed: 14

Average Probabilities:
  Squat               :  92.50%
  Pushup              :   4.20%
  Running             :   2.10%
  ...
```

**Step 5: Check Results**

The JSON file is automatically saved as `prediction_result.json`:
```powershell
cat ./prediction_result.json
```

Or view the training report:
```powershell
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



## License

This project is provided as-is for educational and research purposes.

---

## Additional Resources

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [1D CNN for Time Series](https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html)
- [Sensor Data Analysis](https://en.wikipedia.org/wiki/Inertial_measurement_unit)

**Happy Training! 🚀💪**
