#!/usr/bin/env python3


import os
import sys

# Add src to path
sys.path.append('src')

from cnn_mel_feature_extractor import MelSpectrogramExtractor

def main():
    print("Mel-Spectrogram Extraction")
    print("="*60)
    
    try:
        # Initialize feature extractor
        print("Initializing mel-spectrogram extractor...")
        extractor = MelSpectrogramExtractor(
            target_duration=6.0,
            sample_rate=16000,
            n_mels=128,
            n_fft=2048,
            hop_length=512,
            target_shape=(128, 128)
        )
        
        # Process dataset
        dataset_dir = "master_dataset"
        output_dir = "mel_spectrograms"
        
        print(f"Processing dataset from: {dataset_dir}")
        print(f"Output directory: {output_dir}")
        
        # Check if dataset exists
        if not os.path.exists(dataset_dir):
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
        
        # Process dataset
        stats = extractor.process_dataset(
            dataset_dir=dataset_dir,
            output_dir=output_dir,
            max_files_per_class=None  # Process all files
        )
        
        print("Mel-spectrogram extraction completed successfully!")
        
    except Exception as e:
        print(f"Extraction failed: {e}")
        raise

if __name__ == "__main__":
    main()


