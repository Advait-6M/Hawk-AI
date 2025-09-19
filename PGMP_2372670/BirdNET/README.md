# BirdNET Binary Classifier Training Script

This script trains a binary bird classifier using the BirdNET analyzer framework. It creates a custom classifier that can distinguish between bird sounds and non-bird sounds using a frozen BirdNET backbone with a custom classification head.

## Overview

The script performs the following tasks:
- Trains a binary classifier (bird vs. not-bird) using BirdNET's frozen feature extractor
- Uses focal loss and label smoothing for better performance on imbalanced datasets
- Generates comprehensive training reports and evaluation metrics
- Creates visualization plots for training progress and model performance
- Saves the trained model and training history

## Prerequisites

### System Requirements
- **Python**: 3.11 or higher
- **Operating System**: Windows, macOS, or Linux
- **Memory**: At least 8GB RAM (16GB+ recommended)
- **Storage**: At least 5GB free space for datasets and outputs
- **GPU**: Optional but recommended for faster training (CUDA-compatible GPU)

### Required Python Packages

Install the following packages using pip:

```bash
pip install tensorflow>=2.15.1
pip install scikit-learn>=1.6.1
pip install librosa
pip install resampy
pip install tqdm
pip install pandas
pip install matplotlib
pip install seaborn
pip install numpy
```

Or install all at once:
```bash
pip install tensorflow>=2.15.1 scikit-learn>=1.6.1 librosa resampy tqdm pandas matplotlib seaborn numpy
```

### BirdNET Analyzer Installation

The script requires the BirdNET analyzer package. Install it using:

```bash
pip install birdnet-analyzer
```

**Note**: If you encounter issues with the BirdNET analyzer installation, you may need to install it from source or use the specific version that matches your system.

## Dataset Structure

The script expects a specific dataset structure. Create the following directory structure:

```
master_dataset/
├── train/
│   ├── bird/
│   │   ├── audio_file_1.wav
│   │   ├── audio_file_2.wav
│   │   └── ...
│   └── not_bird/
│       ├── audio_file_1.wav
│       ├── audio_file_2.wav
│       └── ...
├── val/
│   ├── bird/
│   │   └── ...
│   └── not_bird/
│       └── ...
└── test/
    ├── bird/
    │   └── ...
    └── not_bird/
        └── ...
```


## Usage

### Basic Usage

1. **Prepare your dataset** following the structure described above
2. **Place the script** in the same directory as your `master_dataset` folder
3. **Run the script**:

```bash
python train_bird_classifier.py
```

### Script Configuration

The script uses the following default parameters (can be modified in the script):

```python
# Training parameters
epochs = 50
batch_size = 64
learning_rate = 0.005
hidden_units = 128
dropout = 0.4


# Data paths
train_data = "master_dataset/train"
val_data = "master_dataset/val"
test_data = "master_dataset/test"
output_dir = "custom_bird_classifier"
```

### Customizing Parameters

To modify training parameters, edit the `default_params` dictionary in the `train_model()` function around line 593:

```python
default_params = {
    'epochs': 50,           # Number of training epochs
    'batch_size': 64,       # Batch size for training
    'learning_rate': 0.005, # Learning rate
    'hidden_units': 128,    # Hidden units in classification head
    'dropout': 0.4,         # Dropout rate
    # ... other parameters
}

## Output Files

The script generates several output files in the `custom_bird_classifier/` directory:

### Training Reports
- `training_history_YYYYMMDD_HHMMSS.md` - Detailed training report with metrics
- `training_history.pkl` - Pickle file with complete training data

### Visualization Plots
- `training_plots/training_history.png` - Training/validation accuracy and loss curves
- `training_plots/detailed_metrics.png` - Precision, recall, F1, and learning rate curves
- `evaluation_plots/confusion_matrix.png` - Test set confusion matrix
- `evaluation_plots/roc_curves.png` - ROC curves with AUC scores
- `evaluation_plots/precision_recall_curve.png` - Precision-recall curves
- `evaluation_plots/classification_metrics.png` - Per-class metrics heatmap



## Troubleshooting

### Common Issues

1. **ImportError: No module named 'birdnet_analyzer'**
   - Solution: Install BirdNET analyzer: `pip install birdnet-analyzer`


This script uses the BirdNET analyzer framework. Please refer to the BirdNET project license for usage terms.
