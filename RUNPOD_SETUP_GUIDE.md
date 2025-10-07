# RunPod Setup & Training Continuation Guide

## Current Status
- **Training Progress:** 51,701 steps completed (crashed after ~2 days)
- **Best Model:** Saved at `recipes/ljspeech/vits_single_speaker_optimized/vits_ljspeech_single_speaker_optimized-October-01-2025_10+41PM-dbf1a08a/best_model.pth`
- **Model Size:** 670 MB per checkpoint
- **Repo:** https://github.com/roboticctest/custom-tts.git

## What Was Deleted Before Push
- LJSpeech dataset (2.6 GB compressed + extracted)
- Virtual environment (`venv_tts/`)
- Intermediate checkpoints (kept only `best_model.pth`)

## RunPod Setup Steps

### 1. Clone Repository
```bash
cd /workspace
git clone https://github.com/roboticctest/custom-tts.git
cd custom-tts
```

### 2. Create Virtual Environment
```bash
python3 -m venv venv_tts
source venv_tts/bin/activate
```

### 3. Install Dependencies
```bash
# Install TTS package in editable mode
pip install -e .

# Install additional dependencies
pip install onnx onnxruntime sounddevice
```

### 4. Download LJSpeech Dataset
```bash
cd recipes/ljspeech
bash download_ljspeech.sh

# Ignore ownership warnings - they're harmless
# Verify extraction:
ls -lh LJSpeech-1.1/wavs/ | head -5
```

### 5. Resume Training

**Navigate to training directory:**
```bash
cd /workspace/custom-tts/recipes/ljspeech/vits_single_speaker_optimized
```

**Start training from best checkpoint:**
```bash
python train_vits_optimized.py --restore_path vits_ljspeech_single_speaker_optimized-October-01-2025_10+41PM-dbf1a08a/best_model.pth
```

## Training Configuration
- **Config:** `config_small.json`
- **Model:** Optimized single-speaker VITS
- **Target:** 60-70% smaller than standard VITS
- **Checkpoint Frequency:** Every 10,000 steps
- **Expected Total:** ~100,000-200,000 steps for convergence

## Monitoring Training
```bash
# Check logs
tail -f training.log

# Check GPU usage
nvidia-smi

# List checkpoints
ls -lh vits_ljspeech_single_speaker_optimized-*/
```

## Important Notes
- **Always activate venv:** `source /workspace/custom-tts/venv_tts/bin/activate`
- **Run from recipe dir:** `/workspace/custom-tts/recipes/ljspeech/vits_single_speaker_optimized/`
- **Checkpoints save to:** `vits_ljspeech_single_speaker_optimized-<timestamp>/`
- **Best model:** Automatically tracked as `best_model.pth`

## After Training Completes
```bash
# Export to ONNX
python export_onnx.py --checkpoint_path best_model.pth

# Quantize for faster inference
python quantize_model.py --input_model model.onnx

# Test inference
python demo.py --checkpoint_path best_model.pth
```

## Troubleshooting
- **Import errors:** Make sure you're in the recipe directory, not TTS root
- **CUDA errors:** Check GPU is available with `nvidia-smi`
- **Out of memory:** Reduce batch size in `config_small.json`
- **Dataset not found:** Ensure `LJSpeech-1.1/` exists in `recipes/ljspeech/`

## File Structure
```
/workspace/custom-tts/
├── recipes/ljspeech/
│   ├── LJSpeech-1.1/              # Dataset (download on RunPod)
│   └── vits_single_speaker_optimized/
│       ├── config_small.json      # Training config
│       ├── train_vits_optimized.py
│       ├── best_model.pth         # Resume from here (670 MB)
│       └── vits_ljspeech_single_speaker_optimized-October-01-2025_10+41PM-dbf1a08a/
└── venv_tts/                      # Create on RunPod
```

## Quick Start (TL;DR)
```bash
cd /workspace
git clone https://github.com/roboticctest/custom-tts.git
cd custom-tts
python3 -m venv venv_tts
source venv_tts/bin/activate
pip install -e .
cd recipes/ljspeech
bash download_ljspeech.sh
cd vits_single_speaker_optimized
python train_vits_optimized.py --restore_path vits_ljspeech_single_speaker_optimized-October-01-2025_10+41PM-dbf1a08a/best_model.pth
```
