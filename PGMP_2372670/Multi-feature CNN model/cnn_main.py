import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, Any

# Add src directory to path
sys.path.append('src')

from cnn_feature_extractor import CNNFeatureExtractor
from cnn_model import Custom_CNN
from cnn_dataprocessing import (
    load_master_dataset, prepare_data_with_normalization, save_balanced_corrected_data
)
from cnn_evaluate import (
    print_training_summary, evaluate_model_on_test, generate_test_plots
)
from config.config import *



def train_balanced_corrected_cnn_model(data: Dict[str, Any], 
                                     epochs: int = 50,
                                     batch_size: int = 32,
                                     learning_rate: float = 0.001,
                                     dropout_rate: float = 0.3) -> Dict[str, Any]:
    print("Creating and training balanced CNN model with corrected normalization...")
    
    # Create model
    model = Custom_CNN(
        input_shape=data['X_train'].shape[1:],
        num_classes=2,
        learning_rate=learning_rate,
        dropout_rate=dropout_rate
    )
    
    # Build the model
    model.build_model()
    
    # Print model summary
    print("CNN Model Architecture:")
    print(model.get_model_summary())
    
    # Train the model
    history = model.train(
        X_train=data['X_train'],
        y_train=data['y_train'],
        X_val=data['X_val'],
        y_val=data['y_val'],
        epochs=epochs,
        batch_size=batch_size
    )
    
    # Create output directory
    os.makedirs('output/cnn_model', exist_ok=True)
    
    # Generate visualizations
    print("Generating visualizations...")
    model.plot_training_history('output/cnn_model/training_history.png')
    
    # Plot confusion matrix for validation set
    y_pred, y_pred_proba = model.predict(data['X_val'])
    print(f"Predictions shape: {y_pred.shape}, Probabilities shape: {y_pred_proba.shape}")
    
    # Save the model
    model.save_model('output/cnn_model/best_model.h5')
    
    # Print classification report
    report = model.get_classification_report(
        y_true=data['y_val'],
        y_pred=y_pred,
        class_names=data['label_encoder'].classes_
    )
    
    print("\nValidation Set Classification Report:")
    print(report)
    
    return {
        'model': model,
        'history': history
    }


def main(learning_rate=0.001, dropout_rate=0.3, epochs=50, batch_size=32):
        print("Starting CNN training pipeline with Master Dataset...")
        print(f"Parameters: LR={learning_rate}, Dropout={dropout_rate}, Epochs={epochs}, Batch={batch_size}")
        
        try:
            # Step 1: Load master dataset with train/val/test splits
            train_data, val_data, test_data = load_master_dataset('master_dataset')
            
            # Step 2: Prepare training and validation data with proper normalization
            data = prepare_data_with_normalization(
            'master_dataset', train_data, val_data, cache_dir='output/cnn_features_cache'
            )
            
            # Step 3: Save the training/validation data
            save_balanced_corrected_data(data, 'output/cnn_features')
            
            # Step 4: Train model
            results = train_balanced_corrected_cnn_model(
                data=data,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                dropout_rate=dropout_rate
            )
            
            # Step 5: Print training summary
            print_training_summary(
                results['history'], 
                data['label_encoder']
            )
            
            # Step 6: Prepare test data for evaluation
            print("Preparing test data for evaluation...")
            test_data_dict = prepare_data_with_normalization(
            'master_dataset', test_data, pd.DataFrame(), cache_dir='output/cnn_features_cache', test_only=True
            )
            
            # Step 7: Evaluate model on test data
            test_results = evaluate_model_on_test(results['model'], test_data_dict, data['label_encoder'])
            
            # Step 8: Generate comprehensive test plots
            generate_test_plots(test_results, 'output/test_results')
            
            print("\n CNN training and evaluation completed successfully!")
            print("Model saved to: output/cnn_model/")
            print("Training/Validation data saved to: output/cnn_features/")
            print("Test results and plots saved to: output/test_results/")
            print("Normalization parameters saved for consistent inference!")
            
        except Exception as e:
            print(f"Error in master dataset training pipeline: {e}")
            raise

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Balanced Corrected CNN Model')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate (default: 0.001)')
    parser.add_argument('--dropout_rate', type=float, default=0.3, help='Dropout rate (default: 0.3)')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs (default: 50)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size (default: 32)')
    args = parser.parse_args()
    
    main(
        learning_rate=args.learning_rate,
        dropout_rate=args.dropout_rate,
        epochs=args.epochs,
        batch_size=args.batch_size
    )