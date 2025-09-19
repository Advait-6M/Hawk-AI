#!/usr/bin/env python3


import os
import numpy as np
import librosa
import pandas as pd
from typing import Tuple, List, Dict, Any
from tqdm import tqdm
import pickle

class MelSpectrogramExtractor:
    
    
    def __init__(self, 
                 target_duration: float = 6.0,
                 sample_rate: int = 16000,
                 n_mels: int = 128,
                 n_fft: int = 2048,
                 hop_length: int = 512,
                 target_shape: Tuple[int, int] = (128, 128)):
       
        self.target_duration = target_duration
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.target_shape = target_shape
    
    def load_audio(self, file_path: str) -> np.ndarray:
       
        try:
            # Load audio file
            audio, sr = librosa.load(file_path, sr=self.sample_rate)
            return audio
        except Exception as e:
            print(f"Error loading audio {file_path}: {e}")
            return None
    
    def pad_or_truncate_audio(self, audio: np.ndarray) -> np.ndarray:
       
        target_length = int(self.target_duration * self.sample_rate)
        
        if len(audio) > target_length:
            # Truncate to target length
            audio = audio[:target_length]
        elif len(audio) < target_length:
            # Pad with zeros
            padding = target_length - len(audio)
            audio = np.pad(audio, (0, padding), mode='constant')
        
        return audio
    
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
       
        # Extract mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Resize to target shape if needed
        if mel_spec_db.shape != self.target_shape:
            mel_spec_db = self._resize_spectrogram(mel_spec_db, self.target_shape)
        
        return mel_spec_db
    
    def _resize_spectrogram(self, spectrogram: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
        
        from scipy.ndimage import zoom
        
        # Calculate zoom factors
        mel_zoom = target_shape[0] / spectrogram.shape[0]
        time_zoom = target_shape[1] / spectrogram.shape[1]
        
        # Resize spectrogram
        resized = zoom(spectrogram, (mel_zoom, time_zoom), order=1)
        
        return resized
    
    def process_audio_file(self, file_path: str) -> np.ndarray:
        
        # Load audio
        audio = self.load_audio(file_path)
        if audio is None:
            return None
        
        # Pad or truncate
        audio = self.pad_or_truncate_audio(audio)
        
        # Extract mel-spectrogram
        mel_spec = self.extract_mel_spectrogram(audio)
        
        return mel_spec
    
    def process_dataset(self, 
                       dataset_dir: str,
                       output_dir: str = "mel_spectrograms",
                       max_files_per_class: int = None) -> Dict[str, Any]:
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Create output structure
        for split in ['train', 'val', 'test']:
            for class_name in ['bird', 'not_bird']:
                os.makedirs(os.path.join(output_dir, split, class_name), exist_ok=True)
        
        # Process each split
        stats = {
            'total_processed': 0,
            'total_failed': 0,
            'splits': {}
        }
        
        for split in ['train', 'val', 'test']:
            split_stats = {
                'bird': {'processed': 0, 'failed': 0},
                'not_bird': {'processed': 0, 'failed': 0}
            }
            
            for class_name in ['bird', 'not_bird']:
                class_dir = os.path.join(dataset_dir, split, class_name)
                
                if not os.path.exists(class_dir):
                    print(f"Warning: Directory not found: {class_dir}")
                    continue
                
                # Get audio files
                audio_files = [f for f in os.listdir(class_dir) if f.endswith('.wav')]
                
                if max_files_per_class:
                    audio_files = audio_files[:max_files_per_class]
                
                for audio_file in tqdm(audio_files, desc=f"Processing {split}/{class_name}"):
                    try:
                        # Process audio file
                        audio_path = os.path.join(class_dir, audio_file)
                        mel_spec = self.process_audio_file(audio_path)
                        
                        if mel_spec is not None:
                            # Save mel-spectrogram
                            output_file = os.path.join(output_dir, split, class_name, 
                                                     audio_file.replace('.wav', '.npy'))
                            np.save(output_file, mel_spec)
                            
                            split_stats[class_name]['processed'] += 1
                            stats['total_processed'] += 1
                        else:
                            split_stats[class_name]['failed'] += 1
                            stats['total_failed'] += 1
                            
                    except Exception as e:
                        print(f"Error processing {audio_file}: {e}")
                        split_stats[class_name]['failed'] += 1
                        stats['total_failed'] += 1
            
            stats['splits'][split] = split_stats
        
        # Save processing statistics
        stats_file = os.path.join(output_dir, 'processing_stats.json')
        with open(stats_file, 'w') as f:
            import json
            json.dump(stats, f, indent=2)
        
        print(f"Processing complete!")
        print(f"Total processed: {stats['total_processed']}")
        print(f"Total failed: {stats['total_failed']}")
        print(f"Statistics saved to: {stats_file}")
        
        return stats


