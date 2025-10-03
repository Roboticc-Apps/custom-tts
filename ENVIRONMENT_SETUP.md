# Environment Setup Guide

## Summary

A Python 3.11 virtual environment has been created with all necessary dependencies for training and deploying the optimized single-speaker VITS TTS model.

## Environment Location

```
D:\development\python\TTS\venv_tts\
```

## Installed Packages

### Core TTS
- ✅ TTS 0.22.0 (installed in editable mode)
- ✅ PyTorch 2.8.0+cpu
- ✅ TorchAudio 2.8.0+cpu

### ONNX & Optimization
- ✅ ONNX 1.19.0
- ✅ ONNX Runtime 1.23.0

### Audio Processing
- ✅ Librosa 0.11.0
- ✅ SoundFile 0.13.1
- ✅ SoundDevice 0.5.2

### Training & Utilities
- ✅ NumPy 2.3.3
- ✅ SciPy 1.16.2
- ✅ Trainer 0.0.36
- ✅ Coqpit 0.0.17

## Activation

### Windows (Command Prompt)
```cmd
cd D:\development\python\TTS
venv_tts\Scripts\activate.bat
```

### Windows (PowerShell)
```powershell
cd D:\development\python\TTS
venv_tts\Scripts\Activate.ps1
```

### Git Bash / WSL
```bash
cd /d/development/python/TTS
source venv_tts/Scripts/activate
```

### Quick Activation Script
A batch file has been created for convenience:
```cmd
activate_env.bat
```

## Important Note About Import Errors

⚠️ **IMPORTANT**: Due to TTS being installed in editable mode (`pip install -e .`), you **must not** run Python from the TTS root directory. The repository has a `TTS/` source folder that will conflict with the installed `TTS` package.

**Solution**: Always run scripts from within subdirectories or use absolute paths to the Python executable.

### ✅ Correct Usage

```bash
# From within recipes directory
cd recipes/ljspeech/vits_single_speaker_optimized
python train_vits_optimized.py

# Using absolute path to Python
/d/development/python/TTS/venv_tts/Scripts/python recipes/ljspeech/vits_single_speaker_optimized/train_vits_optimized.py

# From any subdirectory
cd recipes
python ljspeech/vits_single_speaker_optimized/train_vits_optimized.py
```

### ❌ Incorrect Usage

```bash
# DON'T run from TTS root directory
cd /d/development/python/TTS
python recipes/ljspeech/vits_single_speaker_optimized/train_vits_optimized.py  # Will fail!
```

## Verifying Installation

To verify the environment is working correctly:

```bash
# Activate environment
source venv_tts/Scripts/activate

# Navigate to recipes directory
cd recipes/ljspeech/vits_single_speaker_optimized

# Test imports
python -c "import torch; import TTS; import onnx; print('All imports successful!')"

# Check help for training script
python train_vits_optimized.py --help

# Check help for inference script
python inference_streaming.py --help
```

## Next Steps

### 1. Download LJSpeech Dataset

```bash
cd recipes/ljspeech
bash download_ljspeech.sh
```

This will download ~2.6 GB of audio data (13,100 clips).

### 2. Start Training

```bash
cd recipes/ljspeech/vits_single_speaker_optimized
python train_vits_optimized.py
```

Training will take 2-3 days on a modern GPU (RTX 3090/4090).

### 3. Monitor Training

Checkpoints will be saved to:
```
recipes/ljspeech/vits_single_speaker_optimized/
```

TensorBoard logs will also be saved there. To view:
```bash
tensorboard --logdir recipes/ljspeech/vits_single_speaker_optimized
```

### 4. Export & Optimize

After training completes:

```bash
cd recipes/ljspeech/vits_single_speaker_optimized

# Export to ONNX
python export_onnx.py \
    --checkpoint_path best_model.pth \
    --config_path config_small.json \
    --output_path model.onnx

# Quantize to INT8
python quantize_model.py \
    --input_model model.onnx \
    --output_model model_quantized.onnx \
    --quantization_mode dynamic \
    --benchmark

# Test inference
python inference_streaming.py \
    --onnx_model model_quantized.onnx \
    --interactive
```

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'torch'"

**Solution**: Make sure you've activated the virtual environment and are running from a subdirectory (not TTS root).

### Issue: "ImportError: Failed to load PyTorch C extensions"

**Solution**: You're running from the TTS root directory. Navigate to a subdirectory first:
```bash
cd recipes/ljspeech/vits_single_speaker_optimized
```

### Issue: Package installation interrupted

**Solution**: Reinstall the specific package:
```bash
source venv_tts/Scripts/activate
pip install --force-reinstall <package-name>
```

### Issue: CUDA/GPU not available

This is expected and intentional - the environment is configured for CPU training and inference. If you want GPU support:
```bash
pip uninstall torch torchaudio
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## Additional Dependencies (Optional)

For quantization with Intel Neural Compressor:
```bash
pip install neural-compressor
```

For advanced phonemization:
```bash
pip install phonemizer
```

For language-specific support:
```bash
pip install gruut[de,es,fr]
```

## Environment Info

- Python Version: 3.11.9
- Platform: Windows (win_amd64)
- PyTorch Backend: CPU
- Installation Method: pip (editable mode for TTS)

## Files Created

### Training & Inference Scripts
- `recipes/ljspeech/vits_single_speaker_optimized/config_small.json`
- `recipes/ljspeech/vits_single_speaker_optimized/train_vits_optimized.py`
- `recipes/ljspeech/vits_single_speaker_optimized/export_onnx.py`
- `recipes/ljspeech/vits_single_speaker_optimized/quantize_model.py`
- `recipes/ljspeech/vits_single_speaker_optimized/inference_streaming.py`
- `recipes/ljspeech/vits_single_speaker_optimized/demo.py`

### Documentation
- `recipes/ljspeech/vits_single_speaker_optimized/README.md`
- `recipes/ljspeech/vits_single_speaker_optimized/IMPLEMENTATION_SUMMARY.md`
- `recipes/ljspeech/vits_single_speaker_optimized/requirements.txt`

### Environment Helpers
- `activate_env.bat` (Windows quick activation)
- `ENVIRONMENT_SETUP.md` (this file)

## Quick Reference Commands

```bash
# Activate environment
source venv_tts/Scripts/activate

# Download dataset
cd recipes/ljspeech && bash download_ljspeech.sh

# Train model
cd recipes/ljspeech/vits_single_speaker_optimized
python train_vits_optimized.py

# Export to ONNX
python export_onnx.py --checkpoint_path best_model.pth --config_path config_small.json --output_path model.onnx

# Quantize model
python quantize_model.py --input_model model.onnx --output_model model_quantized.onnx

# Test inference
python inference_streaming.py --onnx_model model_quantized.onnx --interactive
```

## Support

For issues or questions:
1. Check `recipes/ljspeech/vits_single_speaker_optimized/README.md`
2. Review `IMPLEMENTATION_SUMMARY.md` for technical details
3. Open an issue on the Coqui TTS GitHub repository

---

**Environment Status**: ✅ Ready for Training

Last Updated: 2025-09-30