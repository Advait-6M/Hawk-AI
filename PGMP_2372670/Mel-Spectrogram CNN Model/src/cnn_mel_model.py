
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from typing import Tuple, Dict, Any, Optional
import pickle

class CNN_MelSpectrogram:
    
    
    def __init__(self, 
                 input_shape: Tuple[int, int] = (128, 128),  
                 num_classes: int = 1,
                 learning_rate: float = 0.0001,
                 dropout_rate: float = 0.3):
      
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate
        self.model = None
        self.history = None
    
    def build_model(self) -> keras.Model:
        
        # Input layer - mel-spectrogram is 2D (mel_bins, time_frames)
        inputs = layers.Input(shape=self.input_shape, name='mel_spectrogram_input')
        
        # Add channel dimension for Conv2D (mel_bins, time_frames, 1)
        x = layers.Reshape((*self.input_shape, 1))(inputs)
        
        # VGG Block 1: 8 filters
        x = layers.Conv2D(8, (3, 3), activation='relu', padding='same', name='conv1_1')(x)
        x = layers.Conv2D(8, (3, 3), activation='relu', padding='same', name='conv1_2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool1')(x)  # (64, 64, 8)
        x = layers.Dropout(self.dropout_rate, name='dropout1')(x)
        
        # VGG Block 2: 16 filters
        x = layers.Conv2D(16, (3, 3), activation='relu', padding='same', name='conv2_1')(x)
        x = layers.Conv2D(16, (3, 3), activation='relu', padding='same', name='conv2_2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool2')(x)  # (32, 32, 16)
        x = layers.Dropout(self.dropout_rate, name='dropout2')(x)
        
        # VGG Block 3: 32 filters
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv3_1')(x)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv3_2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool3')(x)  # (16, 16, 32)
        x = layers.Dropout(self.dropout_rate, name='dropout3')(x)
        
        # VGG Block 4: 64 filters
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv4_1')(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv4_2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool4')(x)  # (8, 8, 64)
        x = layers.Dropout(self.dropout_rate, name='dropout4')(x)
        
        # VGG Block 5: 128 filters
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv5_1')(x)
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv5_2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool5')(x)  # (4, 4, 128)
        x = layers.Dropout(self.dropout_rate, name='dropout5')(x)
        
        # Global Average Pooling
        x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)  # (128,)
        x = layers.Dropout(self.dropout_rate, name='dropout6')(x)
        
        # Classifier - Compact VGG style
        x = layers.Dense(256, activation='relu', name='dense1')(x)
        x = layers.BatchNormalization(name='bn1')(x)
        x = layers.Dropout(self.dropout_rate, name='dropout7')(x)
        
        x = layers.Dense(64, activation='relu', name='dense2')(x)
        x = layers.BatchNormalization(name='bn2')(x)
        x = layers.Dropout(self.dropout_rate, name='dropout8')(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='sigmoid', name='predictions')(x)
        
        # Create model
        self.model = models.Model(inputs=inputs, outputs=outputs, name='VGG_CNN_MelSpectrogram')
        
        # Compile model
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        print("CNN mel-spectrogram model built and compiled successfully")
        print(f"Total parameters: {self.model.count_params():,}")
        
        return self.model
    
    def get_model_summary(self) -> str:
       
        if self.model is None:
            self.build_model()
        
        import io
        import sys
        
        # Capture model summary
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        self.model.summary()
        sys.stdout = old_stdout
        
        return buffer.getvalue()
    
    def train(self, 
              X_train: np.ndarray, 
              y_train: np.ndarray,
              X_val: np.ndarray, 
              y_val: np.ndarray,
              epochs: int = 100,
              batch_size: int = 32,
              validation_split: float = 0.0,
              callbacks_list: Optional[list] = None) -> keras.callbacks.History:
        
        if self.model is None:
            self.build_model()
        
        print(f"Starting mel-spectrogram training for {epochs} epochs...")
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Batch size: {batch_size}")
        
        # Default callbacks if none provided
        if callbacks_list is None:
            callbacks_list = self._get_default_callbacks()
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks_list,
            verbose=1
        )
        
        print("Mel-spectrogram training completed successfully!")
        
        return self.history
    
    def _get_default_callbacks(self) -> list:
       
        callbacks_list = [
            # Early stopping
            callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reduce learning rate on plateau
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1
            ),
            
            # Model checkpoint
            callbacks.ModelCheckpoint(
                filepath='output/cnn_mel_model/best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
        ]
        
        return callbacks_list
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
       
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        y_pred_proba = self.model.predict(X, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        return y_pred, y_pred_proba
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
       
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        y_pred_proba = self.model.predict(X, verbose=0)
        return y_pred_proba
    
    def plot_training_history(self, save_path: str = 'output/cnn_mel_model/training_history.png'):
        
        if self.history is None:
            print("Warning: No training history available. Train the model first.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Mel-Spectrogram Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Mel-Spectrogram Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Mel-spectrogram training history plot saved to {save_path}")
    
    def plot_confusion_matrix(self, 
                            y_true: np.ndarray, 
                            y_pred: np.ndarray,
                            class_names: list = ['bird', 'insect'],
                            save_path: str = 'output/cnn_mel_model/confusion_matrix.png'):
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Mel-Spectrogram Model Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Mel-spectrogram confusion matrix plot saved to {save_path}")
    
    def plot_classification_metrics(self, 
                                  y_true: np.ndarray, 
                                  y_pred: np.ndarray,
                                  class_names: list = ['bird', 'insect'],
                                  save_path: str = 'output/cnn_mel_model/classification_metrics.png'):
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        # Calculate metrics for each class
        precision = precision_score(y_true, y_pred, average=None)
        recall = recall_score(y_true, y_pred, average=None)
        f1 = f1_score(y_true, y_pred, average=None)
        
        # Create metrics matrix
        metrics = np.array([precision, recall, f1])
        metric_names = ['Precision', 'Recall', 'F1-Score']
        
        # Create heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(metrics, 
                   annot=True, 
                   fmt='.3f', 
                   cmap='RdYlBu_r',
                   xticklabels=class_names,
                   yticklabels=metric_names,
                   cbar_kws={'label': 'Score'})
        
        plt.title('Test Set Classification Metrics', fontsize=16, fontweight='bold')
        plt.xlabel('Class', fontsize=12)
        plt.ylabel('Metric', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Classification metrics heatmap saved to {save_path}")
    
    def plot_roc_curves(self, 
                       y_true: np.ndarray, 
                       y_pred_proba: np.ndarray,
                       class_names: list = ['bird', 'insect'],
                       save_path: str = 'output/cnn_mel_model/roc_curves.png'):
        from sklearn.metrics import roc_curve, auc
        
        plt.figure(figsize=(8, 6))
        
        # For binary classification, plot single ROC curve for positive class
        # y_true is already binary (0 or 1)
        # y_pred_proba[:, 1] are probabilities for the positive class
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        
        # Plot ROC curve
        plt.plot(fpr, tpr, color='blue', lw=2,
                label=f'{class_names[1]} (AUC = {roc_auc:.3f})')
        
        # Plot random classifier line
        plt.plot([0, 1], [0, 1], 'k--', lw=2, alpha=0.5, label='Random Classifier')
        
        # Formatting
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - Binary Classification (Test Set)', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right", fontsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"ROC curve plot saved to {save_path}")
    
    def save_model(self, filepath: str = 'output/cnn_mel_model/cnn_mel_model.h5'):
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"Mel-spectrogram model saved to {filepath}")
    
    def load_model(self, filepath: str):
        self.model = keras.models.load_model(filepath)
        print(f"Mel-spectrogram model loaded from {filepath}")
    
    def get_classification_report(self, 
                                y_true: np.ndarray, 
                                y_pred: np.ndarray,
                                class_names: list = ['bird', 'insect']) -> str:
        report = classification_report(
            y_true, y_pred, 
            target_names=class_names,
            output_dict=False
        )
        return report
