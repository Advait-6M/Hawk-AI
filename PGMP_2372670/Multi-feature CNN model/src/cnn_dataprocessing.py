#!/usr/bin/env python3


import os
import numpy as np
import pandas as pd
import hashlib
import json
import pickle
from typing import Dict, Any, List, Tuple, Optional
from sklearn.preprocessing import LabelEncoder

from cnn_feature_extractor import CNNFeatureExtractor

def get_audio_path(dataset_path: str, filepath: str) -> str:
    if filepath.startswith('data/') or filepath.startswith('data\\'):
        return filepath
    elif filepath.startswith('audio/') or filepath.startswith('audio\\'):
        return os.path.join(dataset_path, filepath)
    elif dataset_path == 'master_dataset':
        return os.path.join(dataset_path, filepath)
    else:
        return os.path.join(dataset_path, 'audio', filepath)

def generate_data_split_hash(train_data: pd.DataFrame, val_data: pd.DataFrame) -> str:
    # Create a string representation of the split
    train_files = sorted(train_data['file_path'].tolist())
    val_files = sorted(val_data['file_path'].tolist())
    train_labels = sorted(train_data['true_label'].tolist())
    val_labels = sorted(val_data['true_label'].tolist())
    
    # Create hash string
    split_string = f"train_files:{train_files}|val_files:{val_files}|train_labels:{train_labels}|val_labels:{val_labels}"
    
    # Generate hash
    return hashlib.md5(split_string.encode()).hexdigest()

def generate_feature_config_hash(feature_extractor: CNNFeatureExtractor) -> str:
    config = {
        'sample_rate': feature_extractor.sample_rate,
        'n_fft': feature_extractor.n_fft,
        'hop_length': feature_extractor.hop_length,
        'n_mfcc': feature_extractor.n_mfcc,
        'n_chroma': feature_extractor.n_chroma,
        'target_time_frames': feature_extractor.target_time_frames
    }
    
    config_string = json.dumps(config, sort_keys=True)
    return hashlib.md5(config_string.encode()).hexdigest()

def check_cache_validity(cache_dir: str, 
                        train_data: pd.DataFrame, 
                        val_data: pd.DataFrame,
                        feature_extractor: CNNFeatureExtractor) -> bool:
    
    # Check if cache directory exists
    if not os.path.exists(cache_dir):
        return False
    
    # Check if cache files exist
    required_files = [
        'cache_train_data.npz',
        'cache_corrected_val_data.npz', 
        'cached_metadata.json',
        'cache_normalization_params.pkl'
    ]
    
    for file in required_files:
        if not os.path.exists(os.path.join(cache_dir, file)):
            return False
    
    try:
        # Load cached metadata
        with open(os.path.join(cache_dir, 'cached_metadata.json'), 'r') as f:
            cached_metadata = json.load(f)
        
        # Check data split hash
        current_split_hash = generate_data_split_hash(train_data, val_data)
        if cached_metadata.get('data_split_hash') != current_split_hash:
            return False
        
        # Check feature config hash
        current_config_hash = generate_feature_config_hash(feature_extractor)
        if cached_metadata.get('feature_config_hash') != current_config_hash:
            return False
        
        # Check if cached data shapes match expected
        train_cache = np.load(os.path.join(cache_dir, 'cache_train_data.npz'))
        val_cache = np.load(os.path.join(cache_dir, 'cache_corrected_val_data.npz'))
        
        expected_train_shape = (len(train_data), 7, 20, feature_extractor.target_time_frames)
        expected_val_shape = (len(val_data), 7, 20, feature_extractor.target_time_frames)
        
        if train_cache['X_train'].shape != expected_train_shape:
            return False
            
        if val_cache['X_val'].shape != expected_val_shape:
            return False
        
        return True
        
    except Exception as e:
        return False

def load_cached_features(cache_dir: str) -> Dict[str, Any]:
    
    # Load cached data
    train_cache = np.load(os.path.join(cache_dir, 'cache_train_data.npz'))
    val_cache = np.load(os.path.join(cache_dir, 'cache_corrected_val_data.npz'))
    
    # Load metadata
    with open(os.path.join(cache_dir, 'cached_metadata.json'), 'r') as f:
        metadata = json.load(f)
    
    # Load normalization parameters
    feature_extractor = CNNFeatureExtractor()
    feature_extractor.load_normalization_params(os.path.join(cache_dir, 'cache_normalization_params.pkl'))
    
    # Reconstruct label encoder
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(metadata['label_classes'])
    
    # Prepare data dictionary
    data = {
        'X_train': train_cache['X_train'],
        'y_train': train_cache['y_train'],
        'X_val': val_cache['X_val'],
        'y_val': val_cache['y_val'],
        'label_encoder': label_encoder,
        'feature_extractor': feature_extractor,
        'train_files': metadata['train_files'],
        'val_files': metadata['val_files'],
        'train_labels': metadata['train_labels'],
        'val_labels': metadata['val_labels'],
        'normalization_params': feature_extractor.normalization_params
    }
    
    
    return data

def save_cached_features(data: Dict[str, Any], 
                        cache_dir: str,
                        train_data: pd.DataFrame,
                        val_data: pd.DataFrame,
                        feature_extractor: CNNFeatureExtractor) -> None:
    
    os.makedirs(cache_dir, exist_ok=True)
    
    # Save cached data
    np.savez_compressed(
        os.path.join(cache_dir, 'cache_train_data.npz'),
        X_train=data['X_train'],
        y_train=data['y_train']
    )
    
    np.savez_compressed(
        os.path.join(cache_dir, 'cache_corrected_val_data.npz'),
        X_val=data['X_val'],
        y_val=data['y_val']
    )
    
    # Save normalization parameters
    feature_extractor.save_normalization_params(
        os.path.join(cache_dir, 'cache_normalization_params.pkl')
    )
    
    # Save label encoder
    with open(os.path.join(cache_dir, 'cache_label_encoder.pkl'), 'wb') as f:
        pickle.dump(data['label_encoder'], f)
    
    # Generate hashes for validation
    data_split_hash = generate_data_split_hash(train_data, val_data)
    feature_config_hash = generate_feature_config_hash(feature_extractor)
    
    # Save metadata
    metadata = {
        'data_split_hash': data_split_hash,
        'feature_config_hash': feature_config_hash,
        'label_classes': data['label_encoder'].classes_.tolist(),
        'train_files': data['train_files'],
        'val_files': data['val_files'],
        'train_labels': data['train_labels'],
        'val_labels': data['val_labels'],
        'feature_extractor_params': {
            'sample_rate': feature_extractor.sample_rate,
            'n_fft': feature_extractor.n_fft,
            'hop_length': feature_extractor.hop_length,
            'n_mfcc': feature_extractor.n_mfcc,
            'n_chroma': feature_extractor.n_chroma,
            'target_time_frames': feature_extractor.target_time_frames
        },
        'normalization_stats': feature_extractor.get_normalization_stats()
    }
    
    with open(os.path.join(cache_dir, 'cached_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    

def load_master_dataset(master_dataset_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    
    def load_split_data(split_path: str, split_name: str) -> pd.DataFrame:
        data = []
        
        # Load bird samples
        bird_path = os.path.join(split_path, 'bird')
        if os.path.exists(bird_path):
            bird_files = [f for f in os.listdir(bird_path) if f.endswith('.wav')]
            for file in bird_files:
                data.append({
                    'file_name': file,
                    'file_path': os.path.join(split_name, 'bird', file),
                    'true_label': 'bird',
                    'split': split_name
                })
        
        # Load not_bird samples
        not_bird_path = os.path.join(split_path, 'not_bird')
        if os.path.exists(not_bird_path):
            not_bird_files = [f for f in os.listdir(not_bird_path) if f.endswith('.wav')]
            for file in not_bird_files:
                data.append({
                    'file_name': file,
                    'file_path': os.path.join(split_name, 'not_bird', file),
                    'true_label': 'not_bird',
                    'split': split_name
                })
        
        return pd.DataFrame(data)
    
    # Load all splits
    train_data = load_split_data(os.path.join(master_dataset_path, 'train'), 'train')
    val_data = load_split_data(os.path.join(master_dataset_path, 'val'), 'val')
    test_data = load_split_data(os.path.join(master_dataset_path, 'test'), 'test')
    
    print(f"Master dataset loaded:")
    print(f"  Training: {len(train_data)} samples")
    print(f"  Validation: {len(val_data)} samples")
    print(f"  Test: {len(test_data)} samples")
    print(f"  Total: {len(train_data) + len(val_data) + len(test_data)} samples")
    
    # Show label distributions
    for split_name, split_data in [('Training', train_data), ('Validation', val_data), ('Test', test_data)]:
        print(f"{split_name} data distribution:")
        split_dist = split_data['true_label'].value_counts()
        for label, count in split_dist.items():
            print(f"  {label}: {count} samples ({count/len(split_data)*100:.1f}%)")
    
    return train_data, val_data, test_data

def prepare_data_with_normalization(dataset_path: str, 
                                   train_data: pd.DataFrame, 
                                   val_data: pd.DataFrame, 
                                   cache_dir: str = 'output/cnn_features_cache',
                                   test_only: bool = False) -> Dict[str, Any]:
    
    # Initialize feature extractor
    feature_extractor = CNNFeatureExtractor()
    
    # Handle test-only mode
    if test_only:
        
        # Load normalization parameters from cache
        if not os.path.exists(cache_dir):
            raise FileNotFoundError(f"Cache directory not found: {cache_dir}. Train the model first!")
        
        # Load normalization parameters
        with open(os.path.join(cache_dir, 'cache_normalization_params.pkl'), 'rb') as f:
            normalization_params = pickle.load(f)
        
        # Set normalization parameters properly
        feature_extractor.normalization_params = normalization_params
        feature_extractor.is_normalized = True
        
        # Check if test features are already cached
        test_cache_file = os.path.join(cache_dir, 'cache_test_features.pkl')
        if os.path.exists(test_cache_file):
            with open(test_cache_file, 'rb') as f:
                test_cache = pickle.load(f)
            return test_cache
        
        # Get test file paths and labels
        test_files = [get_audio_path(dataset_path, f) for f in train_data['file_path']]  # train_data contains test data in this mode
        test_labels = train_data['true_label'].tolist()
        
        # Extract and normalize test features
        test_features_raw, y_test = feature_extractor.extract_features_batch(test_files, test_labels)
        test_features_norm = feature_extractor.normalize_features_batch(test_features_raw)
        X_test = np.array(test_features_norm)
        y_test = np.array(y_test)
        
        # Load label encoder from cache
        with open(os.path.join(cache_dir, 'cache_label_encoder.pkl'), 'rb') as f:
            label_encoder = pickle.load(f)
        
        y_test_encoded = label_encoder.transform(test_labels)
        
        # Cache test features for future use
        test_data = {
            'X_test': X_test,
            'y_test': y_test_encoded,
            'test_files': test_files,
            'test_labels': test_labels,
            'label_encoder': label_encoder
        }
        
        # Save test features to cache
        with open(test_cache_file, 'wb') as f:
            pickle.dump(test_data, f)
        print(f"Test data prepared: {X_test.shape}")
        return test_data
    
    # Check if we can use cached features
    if check_cache_validity(cache_dir, train_data, val_data, feature_extractor):
        return load_cached_features(cache_dir)
    
    print("Cache not found or invalid - extracting features from scratch...")
    
    # Get file paths and labels
    train_files = [get_audio_path(dataset_path, f) for f in train_data['file_path']]
    val_files = [get_audio_path(dataset_path, f) for f in val_data['file_path']]
    
    train_labels = train_data['true_label'].tolist()
    val_labels = val_data['true_label'].tolist()
    
    # Step 1: Extract training features
    print("Step 1: Extracting training features")
    train_features_raw, y_train = feature_extractor.extract_features_batch(train_files, train_labels)
    
    # Step 2: Calculate normalization parameters from training data
    print("Step 2: Calculating normalization parameters from training data")
    feature_extractor.calculate_normalization_params(train_features_raw)
    
    # Step 3: Normalize training features
    print("Step 3: Normalizing training features...")
    train_features_norm = feature_extractor.normalize_features_batch(train_features_raw)
    X_train = np.array(train_features_norm)
    y_train = np.array(y_train)
    
    # Step 4: Extract and normalize validation features
    print("Step 4: Extracting and normalizing validation features")
    val_features_raw, y_val = feature_extractor.extract_features_batch(val_files, val_labels)
    val_features_norm = feature_extractor.normalize_features_batch(val_features_raw)
    X_val = np.array(val_features_norm)
    y_val = np.array(y_val)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(train_labels)
    y_val_encoded = label_encoder.transform(val_labels)
    
    # Log normalized feature statistics
    print("Normalized feature statistics:")
    print(f"  Training - Min: {X_train.min():.4f}, Max: {X_train.max():.4f}, Mean: {X_train.mean():.4f}")
    print(f"  Validation - Min: {X_val.min():.4f}, Max: {X_val.max():.4f}, Mean: {X_val.mean():.4f}")
    
    # Prepare data dictionary
    data = {
        'X_train': X_train,
        'y_train': y_train_encoded,
        'X_val': X_val,
        'y_val': y_val_encoded,
        'label_encoder': label_encoder,
        'feature_extractor': feature_extractor,
        'train_files': train_files,
        'val_files': val_files,
        'train_labels': train_labels,
        'val_labels': val_labels,
        'normalization_params': feature_extractor.normalization_params
    }
    
    # Save to cache for future use
    save_cached_features(data, cache_dir, train_data, val_data, feature_extractor)
    
    print("Data preparation complete!")
    print(f"Training data: {X_train.shape}")
    print(f"Validation data: {X_val.shape}")
    print(f"Number of classes: {len(label_encoder.classes_)}")
    
    return data

def save_balanced_corrected_data(data: Dict[str, Any], output_path: str) -> None:
    os.makedirs(output_path, exist_ok=True)
    
    # Save data arrays
    np.savez_compressed(
        os.path.join(output_path, 'balanced_corrected_train_data.npz'),
        X_train=data['X_train'],
        y_train=data['y_train']
    )
    
    np.savez_compressed(
        os.path.join(output_path, 'balanced_corrected_val_data.npz'),
        X_val=data['X_val'],
        y_val=data['y_val']
    )
    
    # Save normalization parameters
    data['feature_extractor'].save_normalization_params(
        os.path.join(output_path, 'normalization_params.pkl')
    )
    
    # Save metadata
    metadata = {
        'label_encoder': data['label_encoder'],
        'train_files': data['train_files'],
        'val_files': data['val_files'],
        'train_labels': data['train_labels'],
        'val_labels': data['val_labels'],
        'feature_extractor_params': {
            'sample_rate': data['feature_extractor'].sample_rate,
            'n_fft': data['feature_extractor'].n_fft,
            'hop_length': data['feature_extractor'].hop_length,
            'n_mfcc': data['feature_extractor'].n_mfcc,
            'n_chroma': data['feature_extractor'].n_chroma,
            'target_time_frames': data['feature_extractor'].target_time_frames
        },
        'normalization_stats': data['feature_extractor'].get_normalization_stats()
    }
    
    with open(os.path.join(output_path, 'balanced_corrected_metadata.pkl'), 'wb') as f:
        pickle.dump(metadata, f)




