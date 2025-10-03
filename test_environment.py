"""Test environment setup"""
import sys

print("=" * 80)
print("Testing Environment Setup")
print("=" * 80)
print(f"\nPython: {sys.version}")

# Test core dependencies
try:
    import torch
    print(f"[OK] PyTorch: {torch.__version__}")
except Exception as e:
    print(f"[FAIL] PyTorch: {e}")

try:
    import torchaudio
    print(f"[OK] TorchAudio: {torchaudio.__version__}")
except Exception as e:
    print(f"[FAIL] TorchAudio: {e}")

try:
    import TTS
    print(f"✓ TTS: {TTS.__version__}")
except Exception as e:
    print(f"✗ TTS: {e}")

try:
    import numpy as np
    print(f"✓ NumPy: {np.__version__}")
except Exception as e:
    print(f"✗ NumPy: {e}")

try:
    import scipy
    print(f"✓ SciPy: {scipy.__version__}")
except Exception as e:
    print(f"✗ SciPy: {e}")

# Test ONNX dependencies
try:
    import onnx
    print(f"✓ ONNX: {onnx.__version__}")
except Exception as e:
    print(f"✗ ONNX: {e}")

try:
    import onnxruntime as ort
    print(f"✓ ONNX Runtime: {ort.__version__}")
except Exception as e:
    print(f"✗ ONNX Runtime: {e}")

# Test audio dependencies
try:
    import sounddevice as sd
    print(f"✓ SoundDevice: {sd.__version__}")
except Exception as e:
    print(f"✗ SoundDevice: {e}")

try:
    import soundfile as sf
    print(f"✓ SoundFile: {sf.__version__}")
except Exception as e:
    print(f"✗ SoundFile: {e}")

try:
    import librosa
    print(f"✓ Librosa: {librosa.__version__}")
except Exception as e:
    print(f"✗ Librosa: {e}")

print("\n" + "=" * 80)
print("Environment Test Complete")
print("=" * 80)