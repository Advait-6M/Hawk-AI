# Hawk-AI — Bioacoustic Sound Event Detection

**Audio ML pipeline that turns noisy field recordings into a trained detection model: 94.0% accuracy in a 2.51 MB edge-deployable model.**

Built independently by [Advait Mandokhot](https://github.com/Advait-6M) (MSc Artificial Intelligence) on raw field recordings provided through a university research collaboration. All signal processing, segmentation, model architecture, training and evaluation work is my own; the dataset was provided by the project supervisor.

## Results

| Metric | Value |
|---|---|
| Detection accuracy | **94.0%** |
| Model size | **2.51 MB** (edge-deployable) |
| Training data | ~4,000 labelled segments from raw field recordings |
| Approach | 3-stage DSP conditioning → adaptive SNR segmentation → dual-path CNN |

## What this project demonstrates

- **Audio DSP**: STFT tonal removal, two-pass spectral gating, Butterworth high-pass filtering
- **Data engineering for ML**: adaptive hysteresis segmentation that estimates the noise floor per recording, so no manual threshold tuning across environments
- **Deep learning**: dual-path CNN (log-mel spectrogram + MFCC/chroma/tonnetz/spectral-contrast/ZCR feature stack), trained from scratch in TensorFlow/Keras
- **Edge ML**: compact 2.51 MB model suitable for on-device deployment

**Stack:** Python · TensorFlow/Keras · librosa · SciPy · NumPy

---

## Overview

Hawk-AI transforms inconsistent, high-noise field recordings into standardized, machine-learning-ready datasets through a three-stage DSP pipeline, adaptive segmentation, and dual-path CNN classification. The system addresses the core challenge in Audio AI: **standardizing highly variable field recordings for reliable classification**.

**Core Problem**: Field recordings exhibit extreme variability in noise characteristics and environmental conditions. Traditional fixed-threshold segmentation fails across different environments, and raw audio contains artifacts that degrade model performance.

---

## System Architecture

**Modular Pipeline:**
```
Raw Field Recording → Acoustic Signal Conditioning (3-Stage DSP) 
→ Intelligent Segmentation (Adaptive Hysteresis) 
→ Feature Extraction & Classification (Dual-Path CNN) 
→ Standardized, Labeled Dataset
```

**Key Features:**
- **Intermediate Caching**: Each DSP stage caches independently, enabling rapid parameter iteration
- **Configuration-Driven**: All parameters exposed as configuration flags for A/B testing
- **Dynamic Output Management**: Timestamped artifacts with full audit trail
- **Separation of Concerns**: Independent modules for processing, segmentation, and classification

---

## Acoustic Signal Conditioning: The DSP Stage

A cascaded three-stage pipeline targeting different noise types:

### Stage 1: Targeted Tonal Removal (STFT/FFT Masking)
Frequency-domain masking removes electronic hum and tonal interference:
**D_filtered[k, n] = D[k, n] × M[k, n]**

Uses perfect reconstruction windowing to avoid artifacts.

### Stage 2: Broadband Suppression (Two-Pass Spectral Gating)
Two-pass spectral gating suppresses wind noise, hiss, and broadband interference:
- **First Pass**: Aggressive noise reduction
- **Second Pass**: Gentle refinement to preserve signal characteristics

### Stage 3: Low-Frequency Attenuation (Butterworth High-Pass IIR Filter)
Butterworth high-pass filter removes low-frequency rumble and DC offset:
**H(z) = (b₀ + b₁z⁻¹ + b₂z⁻² + b₃z⁻³ + b₄z⁻⁴) / (1 + a₁z⁻¹ + a₂z⁻² + a₃z⁻³ + a₄z⁻⁴)**

**Impact**: Transforms highly variable field recordings into standardized, clean audio, significantly reducing classification error rates.

---

## Intelligent Segmentation: Adaptive Hysteresis Algorithm

**Problem**: Fixed-threshold segmentation fails across different recording environments.

**Solution**: Adaptive hysteresis algorithm that automatically estimates noise floor and calculates dynamic SNR thresholds:

**noise_floor_dB = 20 × log₁₀(percentile(RMS(y)))**

Three thresholds calculated relative to noise floor:
- **Detection Threshold** = noise_floor_dB + SNR_detection
- **Boundary Start Threshold** = noise_floor_dB + SNR_boundary_start  
- **Segment End Threshold** = noise_floor_dB + SNR_end

**Key Features:**
- **Backward Boundary Extension**: Searches backward to capture signal onset
- **Silence Tolerance**: Handles natural pauses within bird songs
- **Overlap Prevention**: Prevents overlapping segments

**Result**: Achieves significantly higher segmentation accuracy across diverse recording environments without manual threshold tuning.

---

## Workflow & Classification

### Professional Labeling Workflow
Segmented audio clips imported into **Pro Tools** for high-precision timestamp annotation. Automated segmentation reduces manual work by 70-80% while maintaining labeling precision.

### Dual-Path CNN Architecture

**Path 1: Mel-Spectrogram CNN**
- VGG-style architecture on log-mel spectrograms
- Captures spectral-temporal patterns, effective for frequency-modulated calls

**Path 2: Multi-Feature CNN**
- Multi-channel CNN on acoustic feature stack (MFCC, Chroma, Tonnetz, Spectral Contrast, ZCR)
- Captures harmonic and timbral characteristics, complementary to spectrogram approach

**Result**: Dual-path approach achieves higher accuracy than single-path models.

---

## Future Roadmap: The Discovery Pipeline

### Species Clustering
Transform from classifier to discovery engine: use CNN embeddings for feature space clustering, dimensionality reduction, and hierarchical clustering to identify candidate species clusters.

### Zero-Shot Discovery
Few-shot learning and zero-shot classification to identify novel bird species not in the original training set, enabling scaling to hundreds of species without large labeled datasets.

---

## Technical Stack

**Signal Processing**: STFT, Mel-Spectrogram, Butterworth IIR filters, Spectral Gating  
**Segmentation**: Adaptive SNR-based thresholds, Hysteresis state machine  
**Deep Learning**: TensorFlow/Keras, Dual-path CNN architecture  
**Libraries**: librosa, scipy, tensorflow, noisereduce

---

## Project Structure

```
Hawk-AI/
├── bird_sound_processing_script.py    # Main audio processing pipeline
├── Mel-Spectrogram CNN Model/         # Mel-spectrogram CNN
├── Multi-feature CNN model/           # Multi-feature CNN
└── README.md
```

See individual model directories for `requirements.txt` files.

---

**Built with attention to signal processing fundamentals, scalable architecture, and production-grade engineering practices.**
