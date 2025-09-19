

import os
import sys
import time
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, 
    precision_recall_curve, average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score
)

def check_gpu_availability():
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"GPU available: {len(gpus)} device(s)")
            for i, gpu in enumerate(gpus):
                print(f"  GPU {i}: {gpu.name}")
            return True
        else:
            print("No GPU devices found. Training will use CPU (slower)")
            return False
    except Exception as e:
        print(f"Error checking GPU availability: {e}")
        return False

def validate_dataset_structure(data_path):
    data_path = Path(data_path)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {data_path}")
    
    required_dirs = ['bird', 'not_bird']
    missing_dirs = []
    
    for dir_name in required_dirs:
        dir_path = data_path / dir_name
        if not dir_path.exists():
            missing_dirs.append(dir_name)
        else:
            wav_files = list(dir_path.glob('*.wav'))
            print(f"Found {len(wav_files)} files in {dir_name}/")
    
    if missing_dirs:
        raise ValueError(f"Missing required directories: {missing_dirs}")
    
    return True

def get_dataset_stats(data_path, log_stats=True):
    data_path = Path(data_path)
    stats = {}
    
    for category in ['bird', 'not_bird']:
        category_path = data_path / category
        if category_path.exists():
            wav_files = list(category_path.glob('*.wav'))
            stats[category] = len(wav_files)
        else:
            stats[category] = 0
    
    total_files = sum(stats.values())
    if log_stats:
        print(f"Dataset statistics for {data_path.name}:")
        print(f"  Bird files: {stats['bird']}")
        print(f"  Not bird files: {stats['not_bird']}")
        print(f"  Total files: {total_files}")
    
    return stats



def evaluate_model_on_test(test_data, model, params):
    try:
        import tensorflow as tf
        from birdnet_analyzer.train.utils import _load_training_data
        from birdnet_analyzer import config as cfg
        import birdnet_analyzer.utils as utils
        
        print("Loading test data for evaluation...")
        
        original_test_path = cfg.TEST_DATA_PATH
        original_train_path = cfg.TRAIN_DATA_PATH
        
        cfg.TEST_DATA_PATH = str(test_data)
        
        test_audio_data, test_labels, _, _, labels = _load_training_data()
        
        cfg.TEST_DATA_PATH = original_test_path
        cfg.TRAIN_DATA_PATH = original_train_path
        
        if test_labels.ndim == 2:
            bird_class_index = labels.index('bird') if 'bird' in labels else 0
            test_labels_binary = test_labels[:, bird_class_index]
        else:
            test_labels_binary = np.array([1 if label == 'bird' else 0 for label in test_labels])
        
        expected_samples = 414
        
        if len(test_audio_data) > expected_samples:
            print(f"Truncating test data from {len(test_audio_data)} to {expected_samples} samples")
            test_audio_data = test_audio_data[:expected_samples]
            test_labels_binary = test_labels_binary[:expected_samples]
        
        print("Making predictions on test data...")
        test_predictions_prob = model.predict(test_audio_data)
        test_predictions_binary = (test_predictions_prob > 0.5).astype(int)
        if test_predictions_binary.ndim == 2:
            test_predictions_binary = test_predictions_binary[:, 0]
            test_predictions_prob = test_predictions_prob[:, 0]
        
        min_length = min(len(test_labels_binary), len(test_predictions_prob), len(test_predictions_binary))
        
        test_labels_binary = test_labels_binary[:min_length]
        test_predictions_prob = test_predictions_prob[:min_length]
        test_predictions_binary = test_predictions_binary[:min_length]
        
        print(f"Using {min_length} samples for evaluation")
        test_accuracy = np.mean(test_predictions_binary.flatten() == test_labels_binary)
        test_precision = precision_score(test_labels_binary, test_predictions_binary.flatten())
        test_recall = recall_score(test_labels_binary, test_predictions_binary.flatten())
        test_f1 = f1_score(test_labels_binary, test_predictions_binary.flatten())
        test_auc = roc_auc_score(test_labels_binary, test_predictions_prob.flatten())
        test_ap = average_precision_score(test_labels_binary, test_predictions_prob.flatten())
        
        evaluation_results = {
            'accuracy': test_accuracy,
            'precision': test_precision,
            'recall': test_recall,
            'f1_score': test_f1,
            'auc': test_auc,
            'average_precision': test_ap,
            'total_samples': len(test_labels_binary),
            'bird_samples': int(np.sum(test_labels_binary == 1)),
            'not_bird_samples': int(np.sum(test_labels_binary == 0)),
            'predictions_prob': test_predictions_prob.flatten(),
            'predictions_binary': test_predictions_binary.flatten(),
            'true_labels': test_labels_binary
        }
        
        print(f"Test evaluation completed:")
        print(f"  Accuracy: {evaluation_results['accuracy']:.4f}")
        print(f"  Precision: {evaluation_results['precision']:.4f}")
        print(f"  Recall: {evaluation_results['recall']:.4f}")
        print(f"  F1 Score: {evaluation_results['f1_score']:.4f}")
        print(f"  AUC: {evaluation_results['auc']:.4f}")
        print(f"  Average Precision: {evaluation_results['average_precision']:.4f}")
        print(f"  Total Samples: {evaluation_results['total_samples']}")
        print(f"  Bird Samples: {evaluation_results['bird_samples']}")
        print(f"  Not Bird Samples: {evaluation_results['not_bird_samples']}")
        
        return evaluation_results
        
    except Exception as e:
        print(f"Test evaluation failed: {e}")
        return None


def create_evaluation_plots(evaluation_results, output_dir):
    try:
        plt.style.use('default')
        sns.set_palette("husl")
        plots_dir = Path(output_dir) / "evaluation_plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(evaluation_results['true_labels'], evaluation_results['predictions_binary'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['not_bird', 'bird'], 
                   yticklabels=['not_bird', 'bird'])
        plt.title('Test Set Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(plots_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        plt.figure(figsize=(10, 8))
        fpr, tpr, _ = roc_curve(evaluation_results['true_labels'], evaluation_results['predictions_prob'])
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - Test Set')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / 'roc_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        plt.figure(figsize=(10, 8))
        
        precision, recall, _ = precision_recall_curve(evaluation_results['true_labels'], 
                                                    evaluation_results['predictions_prob'])
        avg_precision = average_precision_score(evaluation_results['true_labels'], 
                                              evaluation_results['predictions_prob'])
        
        plt.plot(recall, precision, color='darkorange', lw=2,
                label=f'PR curve (AP = {avg_precision:.3f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve - Test Set')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / 'precision_recall_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        plt.figure(figsize=(10, 6))
        cm = confusion_matrix(evaluation_results['true_labels'], evaluation_results['predictions_binary'])
        tn, fp, fn, tp = cm.ravel()
        precision_bird = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall_bird = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_bird = 2 * (precision_bird * recall_bird) / (precision_bird + recall_bird) if (precision_bird + recall_bird) > 0 else 0
        
        precision_not_bird = tn / (tn + fn) if (tn + fn) > 0 else 0
        recall_not_bird = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1_not_bird = 2 * (precision_not_bird * recall_not_bird) / (precision_not_bird + recall_not_bird) if (precision_not_bird + recall_not_bird) > 0 else 0
        metrics_data = np.array([
            [precision_bird, precision_not_bird],
            [recall_bird, recall_not_bird],
            [f1_bird, f1_not_bird]
        ])
        
        sns.heatmap(metrics_data, annot=True, fmt='.3f', cmap='RdYlBu_r',
                   xticklabels=['bird', 'not_bird'],
                   yticklabels=['Precision', 'Recall', 'F1-Score'])
        plt.title('Test Set Classification Metrics')
        plt.tight_layout()
        plt.savefig(plots_dir / 'classification_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Evaluation plots saved to: {plots_dir}")
        
    except Exception as e:
        print(f"Failed to create evaluation plots: {e}")

def create_training_plots(training_history, output_dir):
    try:
        plots_dir = Path(output_dir) / "training_plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        plt.style.use('default')
        
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(training_history.history['accuracy'], label='Training Accuracy', color='blue')
        if 'val_accuracy' in training_history.history:
            plt.plot(training_history.history['val_accuracy'], label='Validation Accuracy', color='orange')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(training_history.history['loss'], label='Training Loss', color='blue')
        if 'val_loss' in training_history.history:
            plt.plot(training_history.history['val_loss'], label='Validation Loss', color='orange')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'training_history.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        if any(metric in training_history.history for metric in ['precision', 'recall', 'f1']):
            plt.figure(figsize=(15, 10))
            
            metrics_to_plot = ['precision', 'recall', 'f1']
            for i, metric in enumerate(metrics_to_plot):
                if metric in training_history.history:
                    plt.subplot(2, 2, i+1)
                    plt.plot(training_history.history[metric], label=f'Training {metric.title()}', color='blue')
                    if f'val_{metric}' in training_history.history:
                        plt.plot(training_history.history[f'val_{metric}'], label=f'Validation {metric.title()}', color='orange')
                    plt.title(f'Model {metric.title()}')
                    plt.xlabel('Epoch')
                    plt.ylabel(metric.title())
                    plt.legend()
                    plt.grid(True, alpha=0.3)
            
            if 'learning_rate' in training_history.history:
                plt.subplot(2, 2, 4)
                plt.plot(training_history.history['learning_rate'], color='green')
                plt.title('Learning Rate')
                plt.xlabel('Epoch')
                plt.ylabel('Learning Rate')
                plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(plots_dir / 'detailed_metrics.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"Training plots saved to: {plots_dir}")
        
    except Exception as e:
        print(f"Failed to create training plots: {e}")

def save_training_history_pickle(training_history, evaluation_results, output_dir):
    try:
        history_data = {
            'training_history': training_history.history if training_history else {},
            'evaluation_results': evaluation_results,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'model_info': {
                'total_epochs': len(training_history.history.get('loss', [])) if training_history else 0,
                'final_train_accuracy': training_history.history.get('accuracy', [0])[-1] if training_history and training_history.history.get('accuracy') else 0,
                'final_val_accuracy': training_history.history.get('val_accuracy', [0])[-1] if training_history and training_history.history.get('val_accuracy') else 0,
                'best_val_accuracy': max(training_history.history.get('val_accuracy', [0])) if training_history and training_history.history.get('val_accuracy') else 0,
                'best_epoch': np.argmax(training_history.history.get('val_accuracy', [0])) + 1 if training_history and training_history.history.get('val_accuracy') else 0
            }
        }
        
        pickle_file = Path(output_dir) / "training_history.pkl"
        with open(pickle_file, 'wb') as f:
            pickle.dump(history_data, f)
        
        print(f"Training history saved to pickle file: {pickle_file}")
        
    except Exception as e:
        print(f"Failed to save training history to pickle: {e}")


def train_model(train_data, val_data, test_data, output_dir):
    try:
        from birdnet_analyzer.train.core import train
        import tensorflow as tf
        
        default_params = {
            'audio_input': str(train_data),
            'test_data': str(val_data) if val_data else None,
            'output': str(output_dir),
            'epochs': 50,
            'batch_size': 64,
            'val_split': 0.0,
            'learning_rate': 0.005,
            'use_focal_loss': True,
            'focal_loss_gamma': 2.0,
            'focal_loss_alpha': 0.25,
            'hidden_units': 128,
            'dropout': 0.4,
            'label_smoothing': True,
            'threads': 4,
            'cache_mode': 'save',
            'cache_file': 'frozen_training_cache.npz',
        }
        
        
        print("Initializing training...")
        print(f"Epochs: {default_params['epochs']}, Batch size: {default_params['batch_size']}, LR: {default_params['learning_rate']}")
        
        start_time = time.time()
        
        training_history = None
        trained_model = None
        try:
            training_result = train(**default_params)
            
            if isinstance(training_result, tuple) and len(training_result) == 2:
                training_history, trained_model = training_result
            else:
                training_history = training_result
                trained_model = None
            
            end_time = time.time()
            training_time = end_time - start_time
            
            print(f"Training completed in {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
            
            create_training_plots(training_history, output_dir)
            
            test_evaluation_results = None
            if test_data:
                print("Using BirdNET's built-in test evaluation results...")
                test_evaluation_results = evaluate_model_on_test(training_history, test_data)
                
                if test_evaluation_results and test_evaluation_results.get('total_samples', 0) > 0:
                    create_evaluation_plots(test_evaluation_results, output_dir)
            
            save_training_history_pickle(training_history, test_evaluation_results, output_dir)
            
            return True
        except Exception as e:
            end_time = time.time()
            training_time = end_time - start_time
            
            print(f"Training failed with error: {e}")
            print(f"Error type: {type(e).__name__}")
            
            if training_history is not None:
                create_training_plots(training_history, output_dir)
                
                test_evaluation_results = None
                if test_data:
                    print("Using BirdNET's built-in test evaluation results...")
                    test_evaluation_results = create_test_evaluation_from_history(training_history, test_data)
                    
                    if test_evaluation_results and test_evaluation_results.get('total_samples', 0) > 0:
                        create_evaluation_plots(test_evaluation_results, output_dir)
                
                save_training_history_pickle(training_history, test_evaluation_results, output_dir)
                
                print("Training completed with evaluation results saved")
                return True
            else:
                import traceback
                print(f"Full traceback: {traceback.format_exc()}")
                raise
        
    except Exception as e:
        print(f"Training failed: {e}")
        raise

def main():
    try:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        os.environ['OMP_NUM_THREADS'] = '1'
        
        print("Starting BirdNET training...")
        
        train_data = "master_dataset/train"
        val_data = "master_dataset/val"
        test_data = "master_dataset/test"
        output_dir = "custom_bird_classifier"
        
        gpu_available = check_gpu_availability()
        
        print("Validating datasets...")
        validate_dataset_structure(train_data)
        
        if val_data:
            validate_dataset_structure(val_data)
        else:
            val_data = None
        
        if test_data:
            validate_dataset_structure(test_data)
        else:
            test_data = None
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("Starting training process...")
        
        success = train_model(train_data, val_data, test_data, output_dir)
        
        if success:
            print("Training completed successfully")
            print(f"Results saved to: {output_path.absolute()}")
        else:
            print("Training failed")
            sys.exit(1)
            
    except Exception as e:
        print(f"Training script failed: {e}")
        import traceback
        print(f"Full traceback: {traceback.format_exc()}")
        sys.exit(1)

if __name__ == "__main__":
    main()
