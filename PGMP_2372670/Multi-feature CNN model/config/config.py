"""
Configuration file for Bird Sound Classifier 2 - Audio Feature Extraction
"""

import os

# Dataset paths
DATASET_PATH = "master_dataset"

# Output paths
OUTPUT_PATH = "output"

# Audio processing parameters
SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 512

# Feature extraction parameters
N_MFCC = 20
N_CHROMA = 12

