
## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare data:**
   - Place audio files in `master_dataset/audio/`
   - Ensure `standardized_master_labels.csv` exists in `master_dataset/`

## Usage

### Basic Training
```bash
python cnn_main.py
```

### Custom Parameters
```bash
python cnn_main.py --learning_rate 0.001 --dropout_rate 0.3 --epochs 50 --batch_size 32
```

## Parameters
- `--learning_rate`: Learning rate (default: 0.001)
- `--dropout_rate`: Dropout rate (default: 0.3)
- `--epochs`: Number of epochs (default: 50)
- `--batch_size`: Batch size (default: 32)

## Output
- **Model**: `output/cnn_model/best_model.h5`
- **Training data**: `output/cnn_features/`
- **Test results**: `output/test_results/`
- **Logs**: `logs/`

## Model Architecture
- **Input**: 7-channel spectrogram features (7×20×64)
- **Architecture**: 4 Conv blocks (32→64→128→256 filters) + 2 Dense layers
- **Output**: Binary classification (bird vs not_bird)