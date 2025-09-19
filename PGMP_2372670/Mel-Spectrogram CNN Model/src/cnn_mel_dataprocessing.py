#!/usr/bin/env python3


import os
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pickle

class MelSpectrogramDataLoader:
    
    
    def __init__(self, 
                 data_dir: str = "processed_spectrograms",
                 target_shape: Tuple[int, int] = (128, 128)):
        
        self.data_dir = data_dir
        self.target_shape = target_shape
        self.metadata = {}
        self.class_mapping = {'bird': 0, 'not_bird': 1}
    
    def load_metadata(self) -> Dict[str, pd.DataFrame]:
        metadata = {}
        
        for split in ['train', 'val', 'test']:
            metadata_path = os.path.join(self.data_dir, 'metadata', f'{split}_metadata.csv')
            if os.path.exists(metadata_path):
                metadata[split] = pd.read_csv(metadata_path)
            else:
                print(f"Warning: Metadata file not found: {metadata_path}")
        
        self.metadata = metadata
        return metadata
    
    def load_spectrograms(self, 
                         split: str = 'train',
                         max_samples: int = None) -> Tuple[np.ndarray, np.ndarray]:
      
        spectrograms = []
        labels = []
        
        # Load from mel_spectrograms directory 
        mel_spectrograms_dir = "mel_spectrograms"
        
        for class_name, class_label in self.class_mapping.items():
            class_dir = os.path.join(mel_spectrograms_dir, split, class_name)
            
            if not os.path.exists(class_dir):
                print(f"Warning: Directory not found: {class_dir}")
                continue
            
            # Get all .npy files in the class directory
            npy_files = [f for f in os.listdir(class_dir) if f.endswith('.npy')]
            
            if max_samples:
                npy_files = npy_files[:max_samples // 2]  # Divide by 2 for two classes
            
            for npy_file in tqdm(npy_files, desc=f"Loading {split}/{class_name}"):
                try:
                    # Load spectrogram
                    spectrogram_path = os.path.join(class_dir, npy_file)
                    spectrogram = np.load(spectrogram_path)
                    
                    # Resize to target shape if needed
                    if spectrogram.shape != self.target_shape:
                        spectrogram = self._resize_spectrogram(spectrogram, self.target_shape)
                    
                    spectrograms.append(spectrogram)
                    labels.append(class_label)
                    
                except Exception as e:
                    print(f"Error loading spectrogram {npy_file}: {e}")
                    continue
        
        if not spectrograms:
            raise ValueError(f"No spectrograms found for split '{split}'. Make sure to run the feature extractor first.")
        
        spectrograms = np.array(spectrograms)
        labels = np.array(labels)
        
        return spectrograms, labels
    
    def _resize_spectrogram(self, spectrogram: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
        
        from scipy.ndimage import zoom
        
        # Calculate zoom factors
        mel_zoom = target_shape[0] / spectrogram.shape[0]
        time_zoom = target_shape[1] / spectrogram.shape[1]
        
        # Resize spectrogram
        resized = zoom(spectrogram, (mel_zoom, time_zoom), order=1)
        
        return resized
    
    def get_data_splits(self, 
                       test_size: float = 0.2,
                       val_size: float = 0.1,
                       random_state: int = 42) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
       
        data_splits = {}
        
        # Load all data directly from mel_spectrograms directory
        for split in ['train', 'val', 'test']:
            try:
                X, y = self.load_spectrograms(split)
                data_splits[split] = (X, y)
            except Exception as e:
                print(f"Warning: Split '{split}' not available: {e}")
        
        return data_splits
    
    def get_class_weights(self, split: str = 'train') -> np.ndarray:
       
        # Load the data to count samples per class
        X, y = self.load_spectrograms(split)
        
        # Count samples per class
        unique_classes, class_counts = np.unique(y, return_counts=True)
        
        # Calculate weights (inverse frequency)
        total_samples = len(y)
        num_classes = len(unique_classes)
        
        weights = []
        for class_label in [0, 1]: 
            if class_label in unique_classes:
                class_count = class_counts[unique_classes == class_label][0]
                weight = total_samples / (num_classes * class_count)
                weights.append(weight)
            else:
                weights.append(1.0)
        
        return np.array(weights)
    
    def get_data_info(self) -> Dict[str, Any]:
        if not self.metadata:
            self.load_metadata()
        
        info = {
            'total_splits': len(self.metadata),
            'splits': list(self.metadata.keys()),
            'class_mapping': self.class_mapping,
            'target_shape': self.target_shape
        }
        
        for split, metadata in self.metadata.items():
            info[f'{split}_samples'] = len(metadata)
            info[f'{split}_classes'] = metadata['label'].value_counts().to_dict()
        
        return info
