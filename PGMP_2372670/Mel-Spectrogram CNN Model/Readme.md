
## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare data:**
   - Place audio files in `master_dataset/audio/`
   - Ensure `standardized_master_labels.csv` exists in `master_dataset/`

## Usage

### Step 1: Extract Mel-Spectrograms
```bash
python extract_mel_spectrograms.py
```
This will:
- Process all audio files from `master_dataset/`
- Generate mel-spectrograms (128×128) 
- Save them in `mel_spectrograms/` with train/val/test splits

### Step 2: Train CNN Model
```bash
python cnn_mel_main.py
```

## Model Architecture
- **Input**: Mel-spectrograms (128×128)
- **Architecture**: VGG-style with 5 conv blocks (8→16→32→64→128 filters)
- **Features**: Double conv layers per block, 2×2 max pooling
- **Output**: Binary classification (bird vs insect)

## Output
- **Model**: `output/cnn_mel_model/best_model.h5`
- **Training plots**: `output/cnn_mel_model/training_history.png`
- **Confusion matrix**: `output/cnn_mel_model/confusion_matrix.png`
- **ROC curves**: `output/cnn_mel_model/roc_curves.png`
- **Results**: `output/cnn_mel_model/training_results.json`
- **Logs**: `logs/`

## Processing Parameters
- **Target duration**: 6.0 seconds
- **Sample rate**: 16,000 Hz
- **Mel bins**: 128
- **Target shape**: 128×128
- **Training epochs**: 100
- **Batch size**: 32