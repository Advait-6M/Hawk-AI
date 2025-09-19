

import os
import sys
import numpy as np
import json

# Add src to path
sys.path.append('src')

from cnn_mel_model import CNN_MelSpectrogram
from cnn_mel_dataprocessing import MelSpectrogramDataLoader


def main():
    
    print("CNN Mel-Spectrogram Model Training")
    print("="*60)
    
    try:
        # Initialize data loader
        print("Initializing data loader...")
        data_loader = MelSpectrogramDataLoader(
            data_dir="processed_spectrograms",
            target_shape=(128, 128)  # Resize to square for CNN
        )
        
        # Get dataset info (without requiring metadata)
        dataset_info = data_loader.get_data_info()
        print(f"Dataset info: {dataset_info}")
        
        # Load data splits
        print("Loading data splits...")
        data_splits = data_loader.get_data_splits()
        
        # Extract data
        X_train, y_train = data_splits['train']
        X_val, y_val = data_splits['val']
        X_test, y_test = data_splits['test']
        
        print(f"Training data shape: {X_train.shape}")
        print(f"Validation data shape: {X_val.shape}")
        print(f"Test data shape: {X_test.shape}")
        
        # Calculate class weights
        class_weights = data_loader.get_class_weights('train')
        print(f"Class weights: {class_weights}")
        
        # Initialize CNN model
        print("Initializing CNN mel-spectrogram model...")
        cnn_model = CNN_MelSpectrogram(
            input_shape=(128, 128),
            num_classes=2,
            learning_rate=0.001,
            dropout_rate=0.3
        )
        
        # Build model
        model = cnn_model.build_model()
        print("Model built successfully!")
        
        # Print model summary
        model_summary = cnn_model.get_model_summary()
        print(f"Model Summary:\n{model_summary}")
        
        # Create output directory
        output_dir = "output/cnn_mel_model"
        os.makedirs(output_dir, exist_ok=True)
        
        # Training parameters
        epochs = 100
        batch_size = 32
        
        print(f"Starting training...")
        print(f"Epochs: {epochs}")
        print(f"Batch size: {batch_size}")
        
        # Train model
        history = cnn_model.train(
            X_train, y_train,
            X_val, y_val,
            epochs=epochs,
            batch_size=batch_size
        )
        
        # Plot training history
        print("Plotting training history...")
        cnn_model.plot_training_history()
        
        # Evaluate on test set
        print("Evaluating on test set...")
        y_pred, y_pred_proba = cnn_model.predict(X_test)
        
        # Calculate accuracy
        test_accuracy = np.mean(y_pred == y_test)
        print(f"Test accuracy: {test_accuracy:.4f}")
        
        # Plot confusion matrix
        print("Plotting confusion matrix...")
        cnn_model.plot_confusion_matrix(y_test, y_pred)
        
        # Plot classification metrics heatmap
        print("Plotting classification metrics heatmap...")
        cnn_model.plot_classification_metrics(y_test, y_pred)
        
        # Plot ROC curves
        print("Plotting ROC curves...")
        cnn_model.plot_roc_curves(y_test, y_pred_proba)
        
        # Get classification report
        classification_report = cnn_model.get_classification_report(y_test, y_pred)
        print(f"Classification Report:\n{classification_report}")
        
        # Save model
        print("Saving model...")
        cnn_model.save_model()
        
        # Save training results
        results = {
            'test_accuracy': float(test_accuracy),
            'training_samples': len(X_train),
            'validation_samples': len(X_val),
            'test_samples': len(X_test),
            'epochs_trained': len(history.history['loss']),
            'final_train_accuracy': float(history.history['accuracy'][-1]),
            'final_val_accuracy': float(history.history['val_accuracy'][-1]),
            'final_train_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(history.history['val_loss'][-1]),
            'class_weights': class_weights.tolist(),
            'model_parameters': cnn_model.model.count_params()
        }
        
        results_file = os.path.join(output_dir, "training_results.json")
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved to {results_file}")
        print("Training completed successfully!")
        
    except Exception as e:
        print(f"Training failed: {e}")
        raise

if __name__ == "__main__":
    main()
