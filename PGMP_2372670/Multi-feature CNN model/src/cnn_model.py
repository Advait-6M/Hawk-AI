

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

class Custom_CNN:
    
    
    def __init__(self, 
                 input_shape: Tuple[int, int, int] = (7, 20, 64),
                 num_classes: int = 1,
                 learning_rate: float = 0.001,
                 dropout_rate: float = 0.3):
       
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate
        self.model = None
        self.history = None
    
    def build_model(self) -> keras.Model:
        
        # Input layer
        inputs = layers.Input(shape=self.input_shape, name='audio_input')
        
        # Reshape for Conv2D (add batch dimension is automatic)
        # Input is (channels, height, width) -> (height, width, channels)
        x = layers.Permute((2, 3, 1))(inputs)  # (20, 64, 7)
        
        # First Convolutional Block
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1')(x)
        x = layers.BatchNormalization(name='bn1')(x)
        x = layers.MaxPooling2D((2, 2), name='pool1')(x)  # (10, 32, 32)
        x = layers.Dropout(self.dropout_rate, name='dropout1')(x)
        
        # Second Convolutional Block
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2')(x)
        x = layers.BatchNormalization(name='bn2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool2')(x)  # (5, 16, 64)
        x = layers.Dropout(self.dropout_rate, name='dropout2')(x)
        
        # Third Convolutional Block
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv3')(x)
        x = layers.BatchNormalization(name='bn3')(x)
        x = layers.MaxPooling2D((2, 2), name='pool3')(x)  # (2, 8, 128)
        x = layers.Dropout(self.dropout_rate, name='dropout3')(x)
        
        # Fourth Convolutional Block
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv4')(x)
        x = layers.BatchNormalization(name='bn4')(x)
        x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)  # (256,)
        x = layers.Dropout(self.dropout_rate, name='dropout4')(x)
        
        # Dense layers
        x = layers.Dense(512, activation='relu', name='dense1')(x)
        x = layers.BatchNormalization(name='bn5')(x)
        x = layers.Dropout(self.dropout_rate, name='dropout5')(x)
        
        x = layers.Dense(256, activation='relu', name='dense2')(x)
        x = layers.BatchNormalization(name='bn6')(x)
        x = layers.Dropout(self.dropout_rate, name='dropout6')(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='sigmoid', name='predictions')(x)
        
        # Create model
        self.model = models.Model(inputs=inputs, outputs=outputs, name='Custom_CNN')
        
        # Compile model
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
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
              callbacks_list: Optional[list] = None) -> keras.callbacks.History:
        
        if self.model is None:
            self.build_model()
        
        print(f"Starting training for {epochs} epochs...")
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
        
        print("Training completed successfully!")
        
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
                filepath='output/cnn_model/best_model.h5',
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
    
    def plot_training_history(self, save_path: str = 'output/cnn_model/training_history.png'):
        if self.history is None:
            print("No training history available. Train the model first.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_confusion_matrix(self, 
                            y_true: np.ndarray, 
                            y_pred: np.ndarray,
                            class_names: list = ['bird', 'insect'],
                            save_path: str = 'output/cnn_model/confusion_matrix.png'):
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def save_model(self, filepath: str = 'output/cnn_model/cnn_model.h5'):
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
    
    def load_model(self, filepath: str):
        self.model = keras.models.load_model(filepath)
    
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

