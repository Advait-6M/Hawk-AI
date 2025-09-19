# ProtoCLR Training Pipeline

This repository contains a complete pipeline for training a ProtoCLR (Prototypical Contrastive Learning) model on bird sound classification using Convolutional Vision Transformers (CvT-13).

## Overview

The pipeline consists of two main components:
1. **Audio Preprocessing**: Convert raw audio files to mel-spectrograms
2. **Model Training**: Fine-tune the ProtoCLR model for binary bird sound classification

## Model Architecture

- **Backbone**: CvT-13 (Convolutional Vision Transformer)
- **Input**: 1-channel mel-spectrograms (128 × 301)
- **Output**: Binary classification (bird vs. not_bird)


## Prerequisites


### Dependencies
```bash
pip install torch torchvision torchaudio
pip install pandas numpy scikit-learn
pip install matplotlib seaborn
pip install tqdm
pip install einops
```

## Data Preparation

### 1. Directory Structure
Organize your raw audio data in the following structure:
```
raw_audio_data/
├── bird/
│   ├── audio1.wav
│   ├── audio2.wav
│   └── ...
└── not_bird/
    ├── audio1.wav
    ├── audio2.wav
    └── ...
```


## Step 1: Audio Preprocessing

The `melspectrogram.py` file already contains the `MelSpectrogramProcessor` class for converting audio to mel-spectrograms. You can use it directly in your preprocessing script:


### Preprocessing Workflow

You'll need to create your own preprocessing script that:
1. Loads raw audio files from your dataset
2. Segments them into 6-second clips
3. Uses `MelSpectrogramProcessor` to convert to spectrograms
4. Saves the spectrograms in the expected directory structure
5. Creates metadata CSV files for train/val/test splits

The `train_protoclr.py` script expects the following structure:
```
processed_spectrograms/
├── train/
│   ├── bird/
│   └── not_bird/
├── val/
│   ├── bird/
│   └── not_bird/
├── test/
│   ├── bird/
│   └── not_bird/
└── metadata/
    ├── train_metadata.csv
    ├── val_metadata.csv
    └── test_metadata.csv
```

## Model Training

### 1. Download Pre-trained Weights
Download the pre-trained ProtoCLR weights and place them in the project root:
```bash
# Download protoclr.pth from the original repository
# Place it in the same directory as train_protoclr.py
```

### 2.Configure Training Parameters
Edit the `TrainingConfig` class in `train_protoclr.py` to adjust:
- `batch_size`: Adjust based on your GPU memory (default: 16)
- `num_epochs`: Number of training epochs (default: 50)
- `learning_rate`: Learning rate (default: 2e-4)

### 3. Run Training
```bash
python train_protoclr.py
```

### Training Output
The script will create:
- `models/finetuned_protoclr.pth` - Final trained model
- `checkpoints/` - Model checkpoints during training
- `logs/` - Training logs and plots
- `logs/training_performance.png` - Training curves
- `logs/confusion_matrix.png` - Confusion matrix
- `logs/roc_curves.png` - ROC curves


## License

This project is based on the ProtoCLR implementation and follows the same license terms.


```