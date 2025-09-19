#!/usr/bin/env python3


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score, roc_curve
)

def print_training_summary(history, label_encoder):
    
    print("BALANCED CORRECTED CNN TRAINING SUMMARY")
    
    # Training history
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    
    print(f"Final Training Accuracy: {final_train_acc:.4f}")
    print(f"Final Validation Accuracy: {final_val_acc:.4f}")
    print(f"Final Training Loss: {final_train_loss:.4f}")
    print(f"Final Validation Loss: {final_val_loss:.4f}")
    
    # Best epoch
    best_epoch = np.argmax(history.history['val_accuracy'])
    best_val_acc = history.history['val_accuracy'][best_epoch]
    print(f"\nBest Validation Accuracy: {best_val_acc:.4f} (Epoch {best_epoch + 1})")
    

def evaluate_model_on_test(model, test_data: Dict[str, Any], label_encoder: LabelEncoder) -> Dict[str, Any]:
    
    # Get test predictions
    X_test = test_data['X_test']
    y_test = test_data['y_test']
    
    # Get predictions
    try:
        y_pred_proba = model.predict_proba(X_test)
    except AttributeError
        predictions = model.predict(X_test)
        
        # Handle tuple output (some models return (predictions, additional_info))
        if isinstance(predictions, tuple):
            y_pred_proba = predictions[1] 
        else:
            y_pred_proba = predictions
    
    if y_pred_proba.ndim == 1:
        
        y_pred_proba = np.column_stack([1 - y_pred_proba, y_pred_proba])
    
    # Validate probability array shape for binary classification
    if y_pred_proba.shape[1] != 2:
        raise ValueError(f"Expected 2D probability array with 2 classes, got shape {y_pred_proba.shape}")
    
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Convert back to original labels
    y_test_labels = label_encoder.inverse_transform(y_test)
    y_pred_labels = label_encoder.inverse_transform(y_pred)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    # Get class names
    class_names = label_encoder.classes_
    
    # Calculate per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(y_test, y_pred, average=None)
    
    # Calculate AUC for binary classification
    auc_scores = {}
    if len(class_names) == 2:  # Binary classification
        
        auc_scores[class_names[1]] = roc_auc_score(y_test, y_pred_proba[:, 1])
        # Also calculate AUC for class 0 for completeness
        auc_scores[class_names[0]] = roc_auc_score(y_test == 0, y_pred_proba[:, 0])
    else:
        # Multi-class classification
        for i, class_name in enumerate(class_names):
            auc_scores[class_name] = roc_auc_score(y_test == i, y_pred_proba[:, i], multi_class='ovr')
    
    # Create results dictionary
    results = {
        'accuracy': accuracy,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_test_labels': y_test_labels,
        'y_pred_labels': y_pred_labels,
        'y_pred_proba': y_pred_proba,
        'class_names': class_names,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'support': support,
        'auc_scores': auc_scores,
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }
    
    # Print results
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Test Results by Class:")
    for i, class_name in enumerate(class_names):
        print(f"  {class_name}:")
        print(f"    Precision: {precision[i]:.4f}")
        print(f"    Recall: {recall[i]:.4f}")
        print(f"    F1-Score: {f1[i]:.4f}")
        print(f"    AUC: {auc_scores[class_name]:.4f}")
        print(f"    Support: {support[i]}")
    
    return results

def generate_test_plots(results: Dict[str, Any], output_dir: str = 'output/test_results'):
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = results['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=results['class_names'], 
                yticklabels=results['class_names'])
    plt.title('Test Set Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Classification Report Heatmap
    plt.figure(figsize=(10, 6))
    metrics = ['Precision', 'Recall', 'F1-Score']
    values = np.array([results['precision'], results['recall'], results['f1']])
    
    sns.heatmap(values, annot=True, fmt='.3f', cmap='RdYlBu_r',
                xticklabels=results['class_names'], 
                yticklabels=metrics)
    plt.title('Test Set Classification Metrics')
    plt.xlabel('Class')
    plt.ylabel('Metric')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'classification_metrics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Prediction Confidence Distribution
    plt.figure(figsize=(12, 8))
    
    # Plot confidence distributions for each class
    for i, class_name in enumerate(results['class_names']):
        plt.subplot(2, 2, i+1)
        class_mask = results['y_test'] == i
        class_confidences = results['y_pred_proba'][class_mask, i]
        
        plt.hist(class_confidences, bins=30, alpha=0.7, edgecolor='black')
        plt.title(f'{class_name} - Prediction Confidence Distribution')
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confidence_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. ROC Curves (for binary classification)
    if len(results['class_names']) == 2:
        plt.figure(figsize=(8, 6))
        
       
        y_binary = results['y_test']  # Already binary (0 or 1)
        y_prob_positive = results['y_pred_proba'][:, 1] 
        
        fpr, tpr, _ = roc_curve(y_binary, y_prob_positive)
        auc = results['auc_scores'][results['class_names'][1]]
        
        plt.plot(fpr, tpr, label=f'{results["class_names"][1]} (AUC = {auc:.3f})', 
                linewidth=2, color='blue')
        
        # Plot random classifier line
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
        
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Binary Classification (Test Set)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'roc_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 5. Overall Performance Summary
    plt.figure(figsize=(12, 6))
    
    # Accuracy bar
    plt.subplot(1, 2, 1)
    plt.bar(['Test Accuracy'], [results['accuracy']], color='skyblue', alpha=0.7)
    plt.title('Overall Test Accuracy')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    
    # Add value on bar
    plt.text(0, results['accuracy'] + 0.01, f'{results["accuracy"]:.3f}', 
             ha='center', va='bottom', fontweight='bold')
    
    # Per-class F1 scores
    plt.subplot(1, 2, 2)
    bars = plt.bar(results['class_names'], results['f1'], color=['lightcoral', 'lightgreen'], alpha=0.7)
    plt.title('F1-Score by Class')
    plt.ylabel('F1-Score')
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    
    # Add values on bars
    for bar, f1_score in zip(bars, results['f1']):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{f1_score:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'performance_summary.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save detailed results to CSV
    results_df = pd.DataFrame({
        'true_label': results['y_test_labels'],
        'predicted_label': results['y_pred_labels'],
        'confidence': np.max(results['y_pred_proba'], axis=1),
        'bird_probability': results['y_pred_proba'][:, 0] if len(results['class_names']) == 2 else results['y_pred_proba'][:, 0],
        'not_bird_probability': results['y_pred_proba'][:, 1] if len(results['class_names']) == 2 else results['y_pred_proba'][:, 1]
    })
    
    results_df.to_csv(os.path.join(output_dir, 'test_predictions.csv'), index=False)
