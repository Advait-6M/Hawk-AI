

import os
import numpy as np
import librosa
import pickle
from typing import Dict, List, Tuple, Optional, Union, Any
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class CNNFeatureExtractor:
   
    
    def __init__(self, 
                 sample_rate: int = 22050,
                 n_fft: int = 2048,
                 hop_length: int = 512,
                 n_mfcc: int = 20,
                 n_chroma: int = 12,
                 target_time_frames: int = 64):
        
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mfcc = n_mfcc
        self.n_chroma = n_chroma
        self.target_time_frames = target_time_frames
        
        # Normalization parameters (will be calculated from training data)
        self.normalization_params = None
        self.is_normalized = False
    
    def pad_audio(self, audio: np.ndarray, min_duration: float = 1.0) -> np.ndarray:
        current_duration = len(audio) / self.sample_rate
        
        if current_duration < min_duration:
            target_length = int(min_duration * self.sample_rate)
            padding_length = target_length - len(audio)
            padded_audio = np.pad(audio, (0, padding_length), mode='constant', constant_values=0)
            return padded_audio
        
        return audio
    
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        try:
            # Extract MFCC
            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=self.sample_rate,
                n_mfcc=self.n_mfcc,
                n_fft=self.n_fft,
                hop_length=self.hop_length
            )
            
            # Resize to target time frames
            mfcc_resized = self._resize_to_target_frames(mfcc)
            
            return mfcc_resized
            
        except Exception as e:
            return np.zeros((self.n_mfcc, self.target_time_frames))
    
    def extract_chroma_stft(self, audio: np.ndarray) -> np.ndarray:
        try:
            chroma = librosa.feature.chroma_stft(
                y=audio,
                sr=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_chroma=self.n_chroma
            )
            
            # Resize to target time frames
            chroma_resized = self._resize_to_target_frames(chroma)
            
            return chroma_resized
            
        except Exception as e:
            return np.zeros((self.n_chroma, self.target_time_frames))
    
    def extract_chroma_cqt(self, audio: np.ndarray) -> np.ndarray:
        try:
            chroma_cqt = librosa.feature.chroma_cqt(
                y=audio,
                sr=self.sample_rate,
                hop_length=self.hop_length,
                n_chroma=self.n_chroma
            )
            
            # Resize to target time frames
            chroma_cqt_resized = self._resize_to_target_frames(chroma_cqt)
            
            return chroma_cqt_resized
            
        except Exception as e:
            return np.zeros((self.n_chroma, self.target_time_frames))
    
    def extract_chroma_cens(self, audio: np.ndarray) -> np.ndarray:
        try:
            chroma_cens = librosa.feature.chroma_cens(
                y=audio,
                sr=self.sample_rate,
                hop_length=self.hop_length,
                n_chroma=self.n_chroma
            )
            
            # Resize to target time frames
            chroma_cens_resized = self._resize_to_target_frames(chroma_cens)
            
            return chroma_cens_resized
            
        except Exception as e:
            return np.zeros((self.n_chroma, self.target_time_frames))
    
    def extract_tonnetz(self, audio: np.ndarray) -> np.ndarray:
        try:
            tonnetz = librosa.feature.tonnetz(
                y=audio,
                sr=self.sample_rate,
                chroma=None  # Will compute chroma internally
            )
            
            # Resize to target time frames
            tonnetz_resized = self._resize_to_target_frames(tonnetz)
            
            return tonnetz_resized
            
        except Exception as e:
            return np.zeros((6, self.target_time_frames))
    
    def extract_spectral_contrast(self, audio: np.ndarray) -> np.ndarray:
        try:
            contrast = librosa.feature.spectral_contrast(
                y=audio,
                sr=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length
            )
            
            # Resize to target time frames
            contrast_resized = self._resize_to_target_frames(contrast)
            
            return contrast_resized
            
        except Exception as e:
            return np.zeros((7, self.target_time_frames))
    
    def extract_zero_crossing_rate(self, audio: np.ndarray) -> np.ndarray:
        try:
            zcr = librosa.feature.zero_crossing_rate(
                audio,
                frame_length=self.n_fft,
                hop_length=self.hop_length
            )
            
            # Resize to target time frames
            zcr_resized = self._resize_to_target_frames(zcr)
            
            return zcr_resized
            
        except Exception as e:
            return np.zeros((1, self.target_time_frames))
    
    def _resize_to_target_frames(self, feature: np.ndarray) -> np.ndarray:
        if feature.shape[1] == self.target_time_frames:
            return feature
        
        # Use linear interpolation to resize
        from scipy import interpolate
        
        n_features, n_frames = feature.shape
        
        # Create interpolation function
        x_old = np.linspace(0, 1, n_frames)
        x_new = np.linspace(0, 1, self.target_time_frames)
        
        resized_feature = np.zeros((n_features, self.target_time_frames))
        
        for i in range(n_features):
            f = interpolate.interp1d(x_old, feature[i, :], kind='linear', 
                                   bounds_error=False, fill_value='extrapolate')
            resized_feature[i, :] = f(x_new)
        
        return resized_feature
    
    def extract_all_features(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        # Pad audio to minimum duration
        padded_audio = self.pad_audio(audio, min_duration=1.0)
        
        # Extract all features
        features = {
            'mfcc': self.extract_mfcc(padded_audio),
            'chroma_stft': self.extract_chroma_stft(padded_audio),
            'chroma_cqt': self.extract_chroma_cqt(padded_audio),
            'chroma_cens': self.extract_chroma_cens(padded_audio),
            'tonnetz': self.extract_tonnetz(padded_audio),
            'spectral_contrast': self.extract_spectral_contrast(padded_audio),
            'zero_crossing_rate': self.extract_zero_crossing_rate(padded_audio)
        }
        
        return features
    
    def create_cnn_input(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        
        
        max_height = 20  # Use MFCC height as reference
        width = self.target_time_frames
        
        cnn_input = np.zeros((7, max_height, width))
        
        # MFCC (no padding needed)
        cnn_input[0, :, :] = features['mfcc']
        
        # Chroma features (pad to max_height)
        cnn_input[1, :features['chroma_stft'].shape[0], :] = features['chroma_stft']
        cnn_input[2, :features['chroma_cqt'].shape[0], :] = features['chroma_cqt']
        cnn_input[3, :features['chroma_cens'].shape[0], :] = features['chroma_cens']
        
        # Tonnetz (pad to max_height)
        cnn_input[4, :features['tonnetz'].shape[0], :] = features['tonnetz']
        
        # Spectral contrast (pad to max_height)
        cnn_input[5, :features['spectral_contrast'].shape[0], :] = features['spectral_contrast']
        
        # ZCR (pad to max_height)
        cnn_input[6, :features['zero_crossing_rate'].shape[0], :] = features['zero_crossing_rate']
        
        return cnn_input
    
    def extract_features_batch(self, 
                              audio_files: List[str], 
                              labels: List[str] = None) -> Tuple[List[np.ndarray], List[str]]:
        features_list = []
        labels_list = labels if labels is not None else []
        
        for i, audio_file in enumerate(audio_files):
            try:
                # Load audio
                audio, sr = librosa.load(audio_file, sr=self.sample_rate)
                
                # Extract features
                features = self.extract_all_features(audio)
                
                # Create CNN input
                cnn_input = self.create_cnn_input(features)
                
                features_list.append(cnn_input)
                    
            except Exception as e:
                # Add zero features for failed files
                features_list.append(np.zeros((7, 20, self.target_time_frames)))
        return features_list, labels_list
    
    def calculate_normalization_params(self, features_list: List[np.ndarray]) -> Dict[str, np.ndarray]:
        if not features_list:
            raise ValueError("No training features provided")
        
        # Stack all training features to calculate global statistics
        all_features = np.stack(features_list)  # Shape: (n_samples, 7, 20, 64)
        
        # Calculate min/max for each channel and time frame
        # Shape: (7, 20, 64) -> we want min/max across samples (axis=0)
        min_vals = np.min(all_features, axis=0)  # Shape: (7, 20, 64)
        max_vals = np.max(all_features, axis=0)  # Shape: (7, 20, 64)
        
        # Handle case where min == max (constant values)
        range_vals = max_vals - min_vals
        range_vals[range_vals == 0] = 1.0  # Avoid division by zero
        
        self.normalization_params = {
            'min_vals': min_vals,
            'max_vals': max_vals,
            'range_vals': range_vals,
            'feature_shape': all_features.shape[1:]  # (7, 20, 64)
        }
        
        self.is_normalized = True
        
        return self.normalization_params
    
    def normalize_features(self, features: np.ndarray) -> np.ndarray:
        if not self.is_normalized:
            raise ValueError("Normalization parameters must be calculated first")
        
        if features.shape != self.normalization_params['feature_shape']:
            raise ValueError(f"Feature shape {features.shape} doesn't match expected {self.normalization_params['feature_shape']}")
        
        # Apply min-max normalization: (x - min) / (max - min)
        min_vals = self.normalization_params['min_vals']
        range_vals = self.normalization_params['range_vals']
        
        normalized_features = (features - min_vals) / range_vals
        
        # Ensure values are in [0, 1] range
        normalized_features = np.clip(normalized_features, 0.0, 1.0)
        
        return normalized_features
    
    def normalize_features_batch(self, features_list: List[np.ndarray]) -> List[np.ndarray]:
        if not self.is_normalized:
            raise ValueError("Normalization parameters must be calculated first")
        
        normalized_features = []
        for features in features_list:
            normalized = self.normalize_features(features)
            normalized_features.append(normalized)
        
        return normalized_features
    
    def save_normalization_params(self, filepath: str):
        if not self.is_normalized:
            raise ValueError("Normalization parameters must be calculated first")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.normalization_params, f)
    
    def load_normalization_params(self, filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Normalization parameters file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            self.normalization_params = pickle.load(f)
        
        self.is_normalized = True
    
    def get_normalization_stats(self) -> Dict[str, Any]:
        if not self.is_normalized:
            return {}
        
        min_vals = self.normalization_params['min_vals']
        max_vals = self.normalization_params['max_vals']
        
        return {
            'min_global': float(np.min(min_vals)),
            'max_global': float(np.max(max_vals)),
            'min_per_channel': [float(np.min(min_vals[i])) for i in range(min_vals.shape[0])],
            'max_per_channel': [float(np.max(max_vals[i])) for i in range(max_vals.shape[0])],
            'feature_shape': self.normalization_params['feature_shape']
        }
