# Workout Predictor

A machine learning pipeline for real-time workout classification and rep completion detection from IMU sensor data. The project contains two independent models:

1. **Workout Classifier** — a 1D CNN that identifies which of 10 exercises is being performed
2. **Rep Completion Detector** — a Random Forest that determines whether a repetition has been completed

> **Important:** Both models are currently trained on synthetic data and will not perform well on real sensor recordings. The workout classifier achieves ~16% accuracy on synthetic test data (vs 10% random chance for 10 classes). Accuracy will improve substantially once trained on real IMU data. See [Using Real Data](#using-real-data).

---

## Table of Contents

- [Project Structure](#project-structure)
- [Setup](#setup)
- [Data Format](#data-format)
- [Training the Workout Classifier](#training-the-workout-classifier)
- [Training the Rep Completion Detector](#training-the-rep-completion-detector)
- [Running Predictions](#running-predictions)
- [Architecture Decisions](#architecture-decisions)
- [Known Limitations](#known-limitations)
- [Using Real Data](#using-real-data)

---

## Project Structure

```
Dashbeast_AI_v2/
├── workout_classifier/
│   ├── model.py                    # 1D CNN architecture
│   ├── dataset.py                  # Data loading, windowing, preprocessing
│   └── __init__.py
├── Rep_completed/
│   ├── rep_completed_train.py      # Training script for rep detector
│   ├── rep_completed_predict.py    # Inference for rep detector
│   ├── rep_completed_data_processor.py  # Feature extraction for rep data
│   ├── workouts_multiclass.csv     # Rep detector training data
│   └── models/
│       ├── rep_completion_model.pkl
│       ├── rep_scaler.pkl
│       └── rep_scaler_params.json
├── data/
│   └── workout_data_full.csv       # Workout classifier training data
├── models/                         # Workout classifier outputs
│   ├── best_model_acc{N}.pth       # Best checkpoint (only one kept)
│   ├── final_model.pth             # Final epoch checkpoint
│   ├── scaler_params.json          # StandardScaler parameters
│   ├── label_mapping.json          # Integer → label name mapping
│   ├── training_history.json       # Loss/accuracy per epoch
│   ├── training_history.png        # Training curves plot
│   ├── confusion_matrix.png        # Confusion matrix on test set
│   └── classification_report.txt   # Per-class precision/recall/F1
├── .venv/                          # Virtual environment (not committed)
├── train.py                        # Workout classifier training script
├── predict.py                      # Workout classifier inference script
├── generate_sample_data.py         # Synthetic data generator (development only)
├── requirements.txt
└── README.md
```

---

## Setup

**Python 3.8+** is required.

### Step 1 — Create the virtual environment (first time only)

```powershell
py -3.11 -m venv .venv
```

### Step 2 — Activate the virtual environment

Do this every time you open a new terminal session before running any project script.

**PowerShell:**
```powershell
.venv\Scripts\activate
```

**Git Bash / MSYS2:**
```bash
source .venv/Scripts/activate
```

Your prompt will change to show `(.venv)` when the environment is active. To deactivate:
```powershell
deactivate
```

### Step 3 — Install dependencies (first time only)

```powershell
pip install -r requirements.txt
```

| Package | Version | Purpose |
|---|---|---|
| torch | ≥ 2.0.0 | 1D CNN training and inference |
| numpy | ≥ 1.24.0 | Numerical operations |
| pandas | ≥ 2.0.0 | CSV loading and manipulation |
| scikit-learn | ≥ 1.3.0 | Preprocessing, Random Forest, metrics |
| matplotlib | ≥ 3.7.0 | Training curve plots |
| seaborn | ≥ 0.12.0 | Confusion matrix heatmap |

### Step 4 — Verify

```powershell
python -c "import torch, numpy, pandas, sklearn; print('OK')"
```

---

## Data Format

### Workout Classifier (`train.py` / `predict.py`)

A CSV file with one row per sensor timestep. Column names must match exactly:

| Column | Description | Unit |
|---|---|---|
| `gyro_x` | Gyroscope X-axis | rad/s |
| `gyro_y` | Gyroscope Y-axis | rad/s |
| `gyro_z` | Gyroscope Z-axis | rad/s |
| `acc_x` | Accelerometer X-axis | m/s² or g |
| `acc_y` | Accelerometer Y-axis | m/s² or g |
| `acc_z` | Accelerometer Z-axis | m/s² or g |
| `mag_x` | Magnetometer X-axis | μT |
| `mag_y` | Magnetometer Y-axis | μT |
| `mag_z` | Magnetometer Z-axis | μT |
| `label` | Exercise name (string) | — |

Supported labels: `Squat`, `Pushup`, `Running`, `Jumping`, `Bicep_Curl`, `Plank`, `Burpee`, `Lunges`, `Situp`, `Rowing`

**Example:**
```csv
gyro_x,gyro_y,gyro_z,acc_x,acc_y,acc_z,mag_x,mag_y,mag_z,label
0.12,0.05,-0.03,1.2,0.8,9.81,25.1,10.3,40.2,Squat
0.15,0.08,-0.02,1.5,0.9,9.79,25.0,10.2,40.1,Squat
```

The `label` column is required for training. For inference CSVs (passed to `predict.py`), the `label` column can be omitted.

### Rep Completion Detector (`Rep_completed/rep_completed_train.py`)

A CSV file where each group of rows identified by `(TaskId, ExerciseName)` represents one complete repetition. Note the different sensor column names from the workout classifier:

| Column | Description |
|---|---|
| `TaskId` | Integer ID grouping rows into a single rep |
| `ExerciseName` | Name of the exercise |
| `Ax` | Accelerometer X-axis |
| `Ay` | Accelerometer Y-axis |
| `Az` | Accelerometer Z-axis |
| `Gx` | Gyroscope X-axis |
| `Gy` | Gyroscope Y-axis |
| `Gz` | Gyroscope Z-axis |

---

## Training the Workout Classifier

> Make sure the virtual environment is active before running these commands (see [Setup](#setup)).

### Step 1 — Prepare training data

**Option A: Use the included synthetic data**

`data/workout_data_full.csv` is already included in the repository. Skip to Step 2.

**Option B: Generate fresh synthetic data** (development/testing only — expect low real-world accuracy):

```powershell
python generate_sample_data.py --num_samples 5000 --output ./data/workout_data.csv
```

This generates 5,000 samples per exercise (50,000 total) as idealized sine waves.

**Option C: Use real sensor data**

Format your recordings as described in [Data Format](#data-format). See [Using Real Data](#using-real-data) for guidance.

### Step 2 — Train

```powershell
python train.py --data_path ./data/workout_data_full.csv
```

With custom settings (use `` ` `` for line continuation in PowerShell):

```powershell
python train.py `
  --data_path ./data/workout_data_full.csv `
  --epochs 150 `
  --batch_size 64 `
  --lr 0.0005
```

Default training settings:

| Parameter | Default | Description |
|---|---|---|
| `--epochs` | 100 | Maximum training epochs |
| `--batch_size` | 32 | Samples per gradient update |
| `--lr` | 0.001 | Initial learning rate (Adam) |
| `--weight_decay` | 1e-5 | L2 regularization |
| `--dropout` | 0.5 | Dropout rate in FC layers |
| `--sequence_length` | 128 | Sliding window length (timesteps) |
| `--overlap` | 0.5 | Window overlap fraction |
| `--test_size` | 0.2 | Fraction of data held out for testing |
| `--val_size` | 0.1 | Fraction of training data used for validation |
| `--patience` | 10 | Early stopping patience (epochs) |
| `--model_dir` | ./models | Output directory |
| `--seed` | 42 | Random seed |

### Step 3 — Close the training plot to finish

When training completes, a plot window opens showing loss and accuracy curves. **Close this window** to allow the script to finish evaluating the model on the test set and saving all output files.

### Step 4 — Review outputs

After the script exits, the `models/` directory contains:

- `best_model_acc{N}.pth` — best checkpoint by validation accuracy (only one file kept)
- `final_model.pth` — model state after the last epoch
- `scaler_params.json` — mean/scale/variance of the StandardScaler (required at inference)
- `label_mapping.json` — integer index → exercise name mapping (required at inference)
- `training_history.png` — loss, accuracy, and learning rate curves
- `confusion_matrix.png` — per-class predictions on the test set
- `classification_report.txt` — precision, recall, F1 per class

The learning rate scheduler (`ReduceLROnPlateau`) halves the LR after 5 epochs of no improvement in validation loss. Early stopping triggers after `--patience` epochs with no improvement in validation accuracy.

---

## Training the Rep Completion Detector

> Make sure the virtual environment is active before running these commands (see [Setup](#setup)).

Run the training script from inside the `Rep_completed/` directory:

```powershell
cd Rep_completed
python rep_completed_train.py
cd ..
```

This reads `workouts_multiclass.csv` from the same directory and saves the model to `Rep_completed/models/`.

The training data only contains completed reps. The script automatically generates negative examples (incomplete reps) by taking the first half of each rep's sensor data and labeling it `0`. Full reps are labeled `1`.

**Outputs (inside `Rep_completed/models/`):**
- `rep_completion_model.pkl` — trained Random Forest
- `rep_scaler.pkl` — fitted StandardScaler
- `rep_scaler_params.json` — scaler parameters in JSON
- `rep_model_metadata.json` — accuracy, feature names, training config

---

## Running Predictions

> Make sure the virtual environment is active before running these commands (see [Setup](#setup)).

### Workout Classifier

**Step 1 — Check that training artifacts exist**

After training, the `models/` directory must contain these three files before inference will work:

```
models/
├── best_model_acc{N}.pth   ← pass this path to --model_path
├── scaler_params.json       ← loaded automatically from --model_dir
└── label_mapping.json       ← loaded automatically from --model_dir
```

If any of these are missing, re-run training first. Check the exact filename:

```powershell
ls ./models/*.pth
```

**Step 2 — Prepare your input CSV**

Create a CSV with one row per sensor timestep. It must have these columns (the `label` column is not required for inference):

```csv
gyro_x,gyro_y,gyro_z,acc_x,acc_y,acc_z,mag_x,mag_y,mag_z
0.12,0.05,-0.03,1.2,0.8,9.81,25.1,10.3,40.2
0.15,0.08,-0.02,1.5,0.9,9.79,25.0,10.2,40.1
```

The file must contain at least 128 rows (the default window length). A typical recording of a few seconds at 50 Hz will have more than enough. A test file is already included at `data/test_squat.csv`.

**Step 3 — Run predict.py**

Replace `best_model_accXX.XX.pth` with the actual filename from Step 1.

To classify a single exercise session and get one prediction:

```powershell
python predict.py --model_path ./models/best_model_accXX.XX.pth --input_csv ./data/test_squat.csv --aggregate
```

To get a per-window prediction across the entire file (useful when the recording spans multiple exercises):

```powershell
python predict.py --model_path ./models/best_model_accXX.XX.pth --input_csv ./data/test_squat.csv
```

All available arguments:

| Argument | Required | Default | Description |
|---|---|---|---|
| `--model_path` | Yes | — | Path to `.pth` checkpoint |
| `--model_dir` | No | `./models` | Folder containing `scaler_params.json` and `label_mapping.json` |
| `--input_csv` | No | — | Path to your sensor data CSV |
| `--overlap` | No | `0.5` | Sliding window overlap fraction (0.0–1.0) |
| `--aggregate` | No | off | Pass this flag to collapse all windows into one result via majority vote |
| `--output` | No | auto | Output JSON path (default: `prediction_result.json` with `--aggregate`, `prediction_results.json` without) |

**Step 4 — Read the output**

With `--aggregate`, the terminal prints:

```
Predicted Workout: Squat
Confidence: 71.43%
Number of Windows Analyzed: 14

Average Probabilities:
  Squat               :  71.43%
  Lunges              :  14.29%
  Bicep_Curl          :   7.14%
  ...
```

And saves `prediction_result.json`:

```json
{
    "predicted_label": "Squat",
    "confidence": 0.7143
}
```

Without `--aggregate`, each window prediction is written to `prediction_results.json` as a list, where each entry includes the predicted label, confidence, and per-class probabilities for that window.

---

### Rep Completion Detector

**Step 1 — Check that training artifacts exist**

```
Rep_completed/models/
├── rep_completion_model.pkl
└── rep_scaler.pkl
```

If missing, train the model first (see [Training the Rep Completion Detector](#training-the-rep-completion-detector)).

**Step 2 — Prepare your input CSV**

The file must use the rep completion format with `TaskId` and `ExerciseName` grouping columns. Each group of rows sharing the same `(TaskId, ExerciseName)` is treated as one rep:

```csv
TaskId,ExerciseName,Ax,Ay,Az,Gx,Gy,Gz
1,Squat,0.12,0.45,-9.8,0.01,-0.02,0.00
1,Squat,0.15,0.48,-9.7,0.02,-0.01,0.01
2,Squat,0.10,0.41,-9.9,0.00,-0.03,0.01
```

**Step 3 — Edit the script to point to your file**

`rep_completed_predict.py` does not have a CLI. Open it and set `csv_path` on line 109 to your file:

```python
# Rep_completed/rep_completed_predict.py, line 109
csv_path = 'your_data.csv'   # ← change this
output_file = 'rep_predictions.json'
```

**Step 4 — Run the script**

```powershell
cd Rep_completed
python rep_completed_predict.py
cd ..
```

**Step 5 — Read the output**

Results are saved to `rep_predictions.json` inside `Rep_completed/`:

```json
{
  "predictions": {
    "Squat": [
      { "TaskId": 1, "ExerciseName": "Squat", "rep_completed": true,  "confidence": 0.87 },
      { "TaskId": 2, "ExerciseName": "Squat", "rep_completed": false, "confidence": 0.74 }
    ]
  },
  "summary": {
    "total_exercises": 1,
    "exercises": {
      "Squat": {
        "total_reps": 2,
        "completed": 1,
        "not_completed": 1,
        "completion_rate": 0.5
      }
    }
  }
}
```

---

## Architecture Decisions

### Why a 1D CNN for workout classification?

Sensor data from an IMU is a multivariate time series. 1D CNNs are well-suited because:

- **Local pattern detection** — convolutional kernels capture short-term motion patterns (e.g., the jerk at the bottom of a squat) without requiring manual feature engineering
- **Translation invariance** — max pooling makes the model less sensitive to exactly when in the window a movement occurs
- **Efficiency** — far fewer parameters than an equivalent RNN/LSTM for the same input length

The model uses 4 conv blocks with progressively larger channel counts (64 → 128 → 256 → 256), each followed by BatchNorm, ReLU, and 2× max pooling. The receptive field grows with each block, allowing the network to capture both fine-grained and longer-range temporal patterns. Two fully connected layers with 0.5 dropout map the extracted features to class logits.

### Why a Random Forest for rep completion?

Rep completion is a simpler binary problem — the input is a fixed set of statistical features (mean, std, min, max, median, peak-to-peak) per sensor axis, not a raw time series. A Random Forest is appropriate because:

- The feature space is low-dimensional (36 features)
- It handles class imbalance better than a shallow neural net out of the box
- No hyperparameter sensitivity (unlike learning rate, sequence length, etc.)
- Fast to train and interpretable via feature importances

### Sliding window strategy

Rather than treating individual timesteps as samples, the pipeline slices the continuous sensor stream into overlapping windows of `sequence_length` timesteps (default 128). Each window is independently classified. Window labels are assigned by **majority vote** — whichever class appears most in that window's label column wins. With 50% overlap, consecutive windows share half their samples, giving the model redundant coverage and smoother predictions at boundaries.

### Normalization

A `StandardScaler` is fit on training data only and saved to `models/scaler_params.json`. At inference, the same mean and scale are applied to incoming sensor data. This ensures the model never sees test distribution statistics during training.

---

## Known Limitations

**Low accuracy on synthetic data (~16%)** — the current training data is computer-generated sine waves, not real human motion. Several exercise classes score 0% recall because the synthetic patterns are too similar to each other after adding noise.

**Data leakage risk with temporal data** — the train/test split is performed at the individual sample level before windowing. For real, temporally contiguous sensor recordings, windows near the split boundary can share samples across train and test. The correct approach for real data is to split by recording session (e.g., by subject or trial ID) before windowing.

**Magnetometer provides little signal on synthetic data** — all synthetic magnetometer channels are set to a constant value. The model learns to effectively ignore these 3 channels. With real data from a properly calibrated sensor, magnetometer readings would add directional context that helps distinguish exercises with different body orientations.

**Rep completion model trained on one-sided data** — negative examples (incomplete reps) are synthetically generated by truncating real reps at the midpoint. This is a heuristic approximation. A model trained on actual incomplete reps would generalize much better.

---

## Using Real Data

To replace the synthetic data with real sensor recordings:

1. **Collect data** using an IMU sensor (e.g., MPU-6050, BNO055, or a smartwatch IMU). Record at a consistent sample rate — 50 Hz or 100 Hz is typical for activity recognition.

2. **Label your recordings** by exercise type and save to CSV with the column names listed in [Data Format](#data-format).

3. **Split by session, not by sample.** If you have multiple recording sessions (e.g., different days or subjects), hold out entire sessions for validation and test rather than randomly sampling rows. Update the `create_dataloaders` call to split on a session ID column to avoid temporal leakage.

4. **Retrain from scratch:**
   ```powershell
   python train.py --data_path ./data/my_real_data.csv --epochs 100
   ```

5. **Check the confusion matrix** in `models/confusion_matrix.png` to identify which exercises are confused with each other. Exercises with similar motion (e.g., Squat vs. Lunges) may need more training samples or a longer `--sequence_length` to differentiate.
