"""
Test using TTS API (the proper way)
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from TTS.api import TTS
import soundfile as sf

model_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/best_model.pth"
config_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/config.json"

print("Initializing TTS...")
tts = TTS(model_path=model_path, config_path=config_path, gpu=False)

print("[OK] TTS initialized\n")

text = "Hello, this is a test of the trained voice model."
print(f"Generating: {text}")

wav = tts.tts(text)

# Save
import numpy as np
sf.write("test_tts_api.wav", wav, 22050)

audio_duration = len(wav) / 22050
print(f"Generated: {audio_duration:.2f}s, {len(wav)} samples")
print(f"Saved to: test_tts_api.wav")
