

"These directories are implemented for the ease of switiching between local and kaggle environment"
"As this script required high GPU memory for training"
# Base directories - MODIFY THESE PATHS FOR YOUR ENVIRONMENT
BASE_DIR = "."  
DATA_DIR = f"{BASE_DIR}/processed_spectrograms"
MODEL_DIR = f"{BASE_DIR}/models"
LOGS_DIR = f"{BASE_DIR}/logs"
CHECKPOINTS_DIR = f"{BASE_DIR}/checkpoints"

# Model and data paths
PRETRAINED_MODEL_PATH = f"{BASE_DIR}/protoclr.pth"  
CVT_MODEL_PATH = f"{BASE_DIR}/cvt.py"  
MELSPECTROGRAM_PATH = f"{BASE_DIR}/melspectrogram.py" 

# Dataset paths
TRAIN_METADATA_PATH = f"{DATA_DIR}/metadata/train_metadata.csv"
VAL_METADATA_PATH = f"{DATA_DIR}/metadata/val_metadata.csv"
TEST_METADATA_PATH = f"{DATA_DIR}/metadata/test_metadata.csv" 
TRAIN_SPECTROGRAMS_DIR = f"{DATA_DIR}/train"
VAL_SPECTROGRAMS_DIR = f"{DATA_DIR}/val"
TEST_SPECTROGRAMS_DIR = f"{DATA_DIR}/test" 

# Output paths
FINAL_MODEL_PATH = f"{MODEL_DIR}/finetuned_protoclr.pth"
TRAINING_LOG_PATH = f"{LOGS_DIR}/training.log"
TENSORBOARD_LOG_DIR = f"{LOGS_DIR}/tensorboard"


import os
import sys
import json
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_curve, auc
from tqdm import tqdm
import warnings
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

# Import model components
sys.path.append(BASE_DIR)
from cvt import cvt13
from melspectrogram import MelSpectrogramProcessor


class TrainingConfig:
    
    def __init__(self):
        # Model parameters
        self.num_classes = 2
        self.freeze_backbone = True
        self.fine_tune_layers = 0  # Number of final layers to fine-tune (0 = only classification head)
        
        # Training parameters - optimized for Kaggle GPU
        self.batch_size = 16
        self.num_epochs = 50
        self.learning_rate = 2e-4
        self.weight_decay = 1e-5
        
        # Learning rate scheduling
        self.use_lr_scheduler = True
        self.scheduler_type = 'cosine'  # 'cosine', 'step', 'plateau'
        self.step_size = 30
        self.gamma = 0.1
        
        # Early stopping
        self.use_early_stopping = True
        self.patience = 10
        self.min_delta = 0.001
        
        # Data augmentation
        self.use_augmentation = True
        self.time_mask_prob = 0.3
        self.freq_mask_prob = 0.3
        self.time_mask_size = 8
        self.freq_mask_size = 4
        
        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_workers = 2 if torch.cuda.is_available() else 0
        
        # Logging and checkpointing
        self.save_every_n_epochs = 5
        self.log_every_n_steps = 25
        self.use_tensorboard = False  
        
        # Class weights (for handling imbalance)
        self.use_class_weights = True
        
        # Mixed precision training for faster convergence
        self.mixed_precision = True
        self.gradient_accumulation_steps = 2
        
    def to_dict(self):
        config_dict = {}
        for k, v in self.__dict__.items():
            if not k.startswith('_'):
                # Convert device to string for JSON serialization
                if isinstance(v, torch.device):
                    config_dict[k] = str(v)
                else:
                    config_dict[k] = v
        return config_dict
    
    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


class SpectrogramDataset(Dataset):
    
    def __init__(self, metadata_path: str, spectrograms_dir: str, config: TrainingConfig, 
                 is_training: bool = True):
        self.metadata = pd.read_csv(metadata_path)
        self.spectrograms_dir = Path(spectrograms_dir)
        self.config = config
        self.is_training = is_training
        
        # Create label mapping
        self.label_to_idx = {'bird': 0, 'not_bird': 1}
        self.idx_to_label = {0: 'bird', 1: 'not_bird'}
        
        print(f"Loaded {len(self.metadata)} samples from {metadata_path}")
        # Adjust to use 'label' column from new metadata
        print(f"Label distribution: {self.metadata['label'].value_counts().to_dict()}")
    
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        
        # Load spectrogram from the correct subfolder
        label_dir = row['label']
        spectrogram_path = self.spectrograms_dir / label_dir / f"{row['segment_id']}.pt"
        if not spectrogram_path.exists():
            # Fallback for old structure if needed, though new one is preferred
            spectrogram_path = self.spectrograms_dir / f"{row['segment_id']}.pt"

        spectrogram = torch.load(spectrogram_path, map_location='cpu')
        
        # Get label from 'label' column
        label = self.label_to_idx[row['label']]
        
        # Apply augmentation if training
        if self.is_training and self.config.use_augmentation:
            spectrogram = self._apply_augmentation(spectrogram)
        
        # Add channel dimension (batch, channels, height, width)
        spectrogram = spectrogram.unsqueeze(0)  # Shape: [1, 128, 301]
        
        return spectrogram, label
    
    def _apply_augmentation(self, spectrogram: torch.Tensor) -> torch.Tensor:
        # Time masking (mask along time dimension - axis 1)
        if torch.rand(1) < self.config.time_mask_prob:
            time_mask_size = torch.randint(1, self.config.time_mask_size + 1, (1,)).item()
            time_start = torch.randint(0, max(1, spectrogram.shape[1] - time_mask_size), (1,)).item()
            spectrogram[:, time_start:time_start + time_mask_size] = 0
        
        # Frequency masking (mask along frequency dimension - axis 0)
        if torch.rand(1) < self.config.freq_mask_prob:
            freq_mask_size = torch.randint(1, self.config.freq_mask_size + 1, (1,)).item()
            freq_start = torch.randint(0, max(1, spectrogram.shape[0] - freq_mask_size), (1,)).item()
            spectrogram[freq_start:freq_start + freq_mask_size, :] = 0
        
        return spectrogram

class FineTunedProtoCLR(nn.Module):
    
    def __init__(self, config: TrainingConfig):
        super().__init__()
        self.config = config
        
        # Load pre-trained ProtoCLR backbone
        self.backbone = cvt13()
        
        # Load pre-trained weights
        if os.path.exists(PRETRAINED_MODEL_PATH):
            print(f"Loading pre-trained weights from {PRETRAINED_MODEL_PATH}")
            checkpoint = torch.load(PRETRAINED_MODEL_PATH, map_location='cpu')
            if 'encoder' in checkpoint:
                # Handle different checkpoint formats
                self.backbone.load_state_dict(checkpoint['encoder'])
            else:
                self.backbone.load_state_dict(checkpoint)
        else:
            print(f"Warning: Pre-trained weights not found at {PRETRAINED_MODEL_PATH}")
            print("Training from scratch...")
        
        # Freeze backbone if specified
        if config.freeze_backbone:
            self._freeze_backbone()
        
        # Fine-tune last few layers if specified
        if config.fine_tune_layers > 0:
            self._unfreeze_last_layers(config.fine_tune_layers)
        
        # Replace classification head
        self.classifier = nn.Linear(384, config.num_classes)  # 384 is the feature dimension
        
        # Initialize classifier
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.constant_(self.classifier.bias, 0)
        
        print(f"Model initialized with {self._count_parameters()} parameters")
        print(f"Trainable parameters: {self._count_trainable_parameters()}")
    
    def _freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("Backbone frozen")
    
    def _unfreeze_last_layers(self, num_layers: int):
        # This is a simplified approach - you might want to be more specific
        # based on the actual CvT architecture
        total_layers = sum(1 for _ in self.backbone.parameters())
        unfrozen_count = 0
        
        for i, (name, param) in enumerate(self.backbone.named_parameters()):
            if i >= total_layers - num_layers:
                param.requires_grad = True
                unfrozen_count += 1
        
        print(f"Unfroze last {num_layers} layers ({unfrozen_count} parameters)")
    
    def _count_parameters(self):
        return sum(p.numel() for p in self.parameters())
    
    def _count_trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, x):
        # Get features from backbone
        features = self.backbone(x)
        
        # Apply classifier
        logits = self.classifier(features)
        
        return logits


class EarlyStopping:
    
    def __init__(self, patience: int = 7, min_delta: float = 0.001, restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False
    
    def save_checkpoint(self, model: nn.Module):
        self.best_weights = model.state_dict().copy()

def calculate_class_weights(dataset: SpectrogramDataset) -> torch.Tensor:
    # Adjust to use 'label' column
    labels = [dataset.label_to_idx[row['label']] for _, row in dataset.metadata.iterrows()]
    class_counts = np.bincount(labels)
    total_samples = len(labels)
    
    # Calculate weights inversely proportional to class frequency
    weights = total_samples / (len(class_counts) * class_counts)
    
    print(f"Class counts: {dict(zip(['bird', 'not_bird'], class_counts))}")
    print(f"Class weights: {dict(zip(['bird', 'not_bird'], weights))}")
    
    return torch.FloatTensor(weights)



def train_one_epoch(model: nn.Module, dataloader: DataLoader, optimizer: optim.Optimizer, 
                   criterion: nn.Module, device: torch.device, epoch: int, config: TrainingConfig,
                   writer: Optional[SummaryWriter] = None, scaler=None) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{config.num_epochs} [Train]', leave=False)
    
    for step, (spectrograms, labels) in enumerate(pbar):
        spectrograms = spectrograms.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        # Gradient accumulation
        if step % config.gradient_accumulation_steps == 0:
            optimizer.zero_grad()
        
        # Forward pass with mixed precision
        if config.mixed_precision and scaler:
            with torch.cuda.amp.autocast():
                outputs = model(spectrograms)
                loss = criterion(outputs, labels) / config.gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (step + 1) % config.gradient_accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
        else:
            outputs = model(spectrograms)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # Statistics
        running_loss += loss.item() * config.gradient_accumulation_steps
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        current_acc = 100. * correct / total
        pbar.set_postfix({
            'Loss': f'{loss.item() * config.gradient_accumulation_steps:.4f}',
            'Acc': f'{current_acc:.2f}%'
        })
        
        # Log to tensorboard
        if writer and step % config.log_every_n_steps == 0:
            global_step = epoch * len(dataloader) + step
            writer.add_scalar('Train/Loss', loss.item(), global_step)
            writer.add_scalar('Train/Accuracy', current_acc, global_step)
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def validate_one_epoch(model: nn.Module, dataloader: DataLoader, criterion: nn.Module,
                      device: torch.device, epoch: int, config: TrainingConfig,
                      writer: Optional[SummaryWriter] = None) -> Tuple[float, float, Dict]:
    """Validate model for one epoch with mixed precision support"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{config.num_epochs} [Val]', leave=False)
        
        for spectrograms, labels in pbar:
            spectrograms = spectrograms.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            # Forward pass with mixed precision
            if config.mixed_precision:
                with torch.cuda.amp.autocast():
                    outputs = model(spectrograms)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(spectrograms)
                loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            current_acc = 100. * correct / total
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{current_acc:.2f}%'
            })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    # Calculate additional metrics
    f1 = f1_score(all_labels, all_predictions, average='weighted')
    
    metrics = {
        'accuracy': epoch_acc,
        'f1_score': f1,
        'report': classification_report(all_labels, all_predictions, target_names=['bird', 'not_bird'], output_dict=True),
        'predictions': all_predictions,
        'labels': all_labels
    }
    
    # Log to tensorboard
    if writer:
        writer.add_scalar('Val/Loss', epoch_loss, epoch)
        writer.add_scalar('Val/Accuracy', epoch_acc, epoch)
        writer.add_scalar('Val/F1_Score', f1, epoch)
    
    return epoch_loss, epoch_acc, metrics



def test_model(model: nn.Module, test_loader: DataLoader, device: torch.device, config: TrainingConfig):
    """Evaluate the final model on the test set"""
    print("\n" + "="*60)
    print("FINAL MODEL EVALUATION ON TEST SET")
    print("="*60)

    model.eval()
    all_predictions = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing', leave=False)
        for spectrograms, labels in pbar:
            spectrograms = spectrograms.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            if config.mixed_precision:
                with torch.cuda.amp.autocast():
                    outputs = model(spectrograms)
            else:
                outputs = model(spectrograms)
            
            _, predicted = torch.max(outputs.data, 1)
            probs = F.softmax(outputs, dim=1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Print classification report
    print("\nTest Set Classification Report:")
    report_str = classification_report(all_labels, all_predictions, target_names=['bird', 'not_bird'])
    print(report_str)
    
    # Log the report
    logger = logging.getLogger(__name__)
    logger.info("Test Set Evaluation:")
    logger.info(report_str)

    report_dict = classification_report(all_labels, all_predictions, target_names=['bird', 'not_bird'], output_dict=True)

    return all_predictions, all_labels, all_probs, report_dict


def generate_and_save_plots(history: Dict, test_metrics: Dict, test_predictions: List, test_labels: List, test_probs: List, output_dir: str):
    """Generate and save all plots and training history"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Save training history
    history_path = f"{output_dir}/training_history.pkl"
    with open(history_path, 'wb') as f:
        pickle.dump(history, f)
    print(f"Training history saved to {history_path}")

    # 2. Plot Training vs. Validation Accuracy and Loss
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    
    ax1.plot(history['train_acc'], label='Training Accuracy')
    ax1.plot(history['val_acc'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(history['train_loss'], label='Training Loss')
    ax2.plot(history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    acc_loss_plot_path = f"{output_dir}/training_performance.png"
    plt.savefig(acc_loss_plot_path)
    plt.close()
    print(f"Training performance plot saved to {acc_loss_plot_path}")

    # 3. Plot Confusion Matrix
    cm = confusion_matrix(test_labels, test_predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['bird', 'not_bird'], yticklabels=['bird', 'not_bird'])
    plt.title('Test Set Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    cm_plot_path = f"{output_dir}/confusion_matrix.png"
    plt.savefig(cm_plot_path)
    plt.close()
    print(f"Confusion matrix plot saved to {cm_plot_path}")

    # 4. Plot Classification Metrics
    metrics_df = pd.DataFrame({
        'bird': [test_metrics['bird']['precision'], test_metrics['bird']['recall'], test_metrics['bird']['f1-score']],
        'not_bird': [test_metrics['not_bird']['precision'], test_metrics['not_bird']['recall'], test_metrics['not_bird']['f1-score']]
    }, index=['Precision', 'Recall', 'F1-Score']).T
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(metrics_df, annot=True, fmt='.3f', cmap='coolwarm_r')
    plt.title('Test Set Classification Metrics')
    plt.xlabel('Metric')
    plt.ylabel('Class')

    metrics_plot_path = f"{output_dir}/classification_metrics.png"
    plt.savefig(metrics_plot_path)
    plt.close()
    print(f"Classification metrics plot saved to {metrics_plot_path}")

    # 5. Plot ROC Curves
    plt.figure(figsize=(10, 8))
    test_probs = np.array(test_probs)
    
    for i, class_name in enumerate(['bird', 'not_bird']):
        fpr, tpr, _ = roc_curve(test_labels, test_probs[:, i], pos_label=i)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{class_name} (AUC = {roc_auc:.3f})')
        
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Test Set')
    plt.legend()
    plt.grid(True)
    
    roc_plot_path = f"{output_dir}/roc_curves.png"
    plt.savefig(roc_plot_path)
    plt.close()
    print(f"ROC curves plot saved to {roc_plot_path}")


def main():
    """Main training function"""
    
    # Create directories
    for dir_path in [MODEL_DIR, LOGS_DIR, CHECKPOINTS_DIR]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Initialize configuration
    config = TrainingConfig()
    print("="*60)
    print("PROTOCLR FINE-TUNING TRAINING")
    print("="*60)
    print(f"Device: {config.device}")
    print(f"Batch size: {config.batch_size}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Epochs: {config.num_epochs}")
    print("="*60)
    
    # Save configuration
    config.save(f"{LOGS_DIR}/training_config.json")
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(TRAINING_LOG_PATH),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    # Initialize tensorboard
    writer = None
    if config.use_tensorboard:
        writer = SummaryWriter(TENSORBOARD_LOG_DIR)
    
    try:
        # Load datasets
        print("Loading datasets...")
        train_dataset = SpectrogramDataset(TRAIN_METADATA_PATH, TRAIN_SPECTROGRAMS_DIR, config, is_training=True)
        val_dataset = SpectrogramDataset(VAL_METADATA_PATH, VAL_SPECTROGRAMS_DIR, config, is_training=False)
        test_dataset = SpectrogramDataset(TEST_METADATA_PATH, TEST_SPECTROGRAMS_DIR, config, is_training=False)
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=config.batch_size, 
            shuffle=True, 
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available()
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=config.batch_size, 
            shuffle=False, 
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available()
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available()
        )
        
        print(f"Train samples: {len(train_dataset)}")
        print(f"Val samples: {len(val_dataset)}")
        print(f"Test samples: {len(test_dataset)}")
        
        # Initialize model
        print("Initializing model...")
        model = FineTunedProtoCLR(config)
        model = model.to(config.device)
        
        # Setup loss function
        if config.use_class_weights:
            class_weights = calculate_class_weights(train_dataset)
            criterion = nn.CrossEntropyLoss(weight=class_weights.to(config.device))
        else:
            criterion = nn.CrossEntropyLoss()
        
        # Setup optimizer
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.AdamW(trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay)
        
        # Setup mixed precision scaler
        scaler = torch.cuda.amp.GradScaler() if config.mixed_precision else None
        
        # Setup learning rate scheduler
        if config.use_lr_scheduler:
            if config.scheduler_type == 'cosine':
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.num_epochs)
            elif config.scheduler_type == 'step':
                scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=config.step_size, gamma=config.gamma)
            elif config.scheduler_type == 'plateau':
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
        
        # Setup early stopping
        early_stopping = EarlyStopping(patience=config.patience, min_delta=config.min_delta) if config.use_early_stopping else None
        
        # Training loop
        print("Starting training...")
        best_val_acc = 0.0
        start_time = time.time()
        
        history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [], 'val_f1': []
        }
        
        for epoch in range(config.num_epochs):
            epoch_start = time.time()
            
            # Train
            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion, config.device, epoch, config, writer, scaler
            )
            
            # Validate
            val_loss, val_acc, val_metrics = validate_one_epoch(
                model, val_loader, criterion, config.device, epoch, config, writer
            )
            
            # Update learning rate
            if config.use_lr_scheduler:
                if config.scheduler_type == 'plateau':
                    scheduler.step(val_loss)
                else:
                    scheduler.step()
            
            # Log epoch results
            epoch_time = time.time() - epoch_start
            current_lr = optimizer.param_groups[0]['lr']
            
            print(f"Epoch {epoch+1}/{config.num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% - "
                  f"F1: {val_metrics['f1_score']:.4f} - "
                  f"LR: {current_lr:.2e} - "
                  f"Time: {epoch_time:.1f}s")
            
            logger.info(f"Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
                       f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, F1: {val_metrics['f1_score']:.4f}")
            
            # Store history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc / 100) # Scale to 0-1
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc / 100) # Scale to 0-1
            history['val_f1'].append(val_metrics['f1_score'])

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'config': config.to_dict()
                }, f"{CHECKPOINTS_DIR}/best_model.pth")
                print(f"New best model saved with val accuracy: {val_acc:.2f}%")
            
            # Save checkpoint every N epochs
            if (epoch + 1) % config.save_every_n_epochs == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'config': config.to_dict()
                }, f"{CHECKPOINTS_DIR}/checkpoint_epoch_{epoch+1}.pth")
            
            # Early stopping check
            if early_stopping and early_stopping(val_loss, model):
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        # Training completed
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time/3600:.2f} hours")
        print(f"Best validation accuracy: {best_val_acc:.2f}%")
        
        # Load the best model for final evaluation
        print("Loading best model for final testing...")
        best_model_path = f"{CHECKPOINTS_DIR}/best_model.pth"
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path)
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            print("No best model checkpoint found. Using the final model state.")
            
        # Run final evaluation on test set
        test_predictions, test_labels, test_probs, test_report = test_model(model, test_loader, config.device, config)
        
        # Generate and save plots
        generate_and_save_plots(
            history=history,
            test_metrics=test_report,
            test_predictions=test_predictions,
            test_labels=test_labels,
            test_probs=test_probs,
            output_dir=LOGS_DIR
        )

        # Save final model
        torch.save(model.state_dict(), FINAL_MODEL_PATH)
        print(f"Final model saved to {FINAL_MODEL_PATH}")
        
        # Print final classification report for validation set
        print("\nFinal Validation Set Classification Report (from best epoch):")
        # You may need to retrieve the best epoch's metrics if you want to be precise
        # This just uses the last validation epoch's metrics for simplicity
        print(classification_report(val_metrics['labels'], val_metrics['predictions'], 
                                   target_names=['bird', 'not_bird']))
        
        logger.info(f"Training completed. Best val accuracy: {best_val_acc:.2f}%")
        
    except Exception as e:
        logger.error(f"Training failed with error: {str(e)}")
        raise e
    
    finally:
        if writer:
            writer.close()

if __name__ == "__main__":
    main()
