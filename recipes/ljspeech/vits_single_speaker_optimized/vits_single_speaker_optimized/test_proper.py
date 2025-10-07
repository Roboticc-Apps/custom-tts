"""
Test with proper config
"""
import torch
import time
import soundfile as sf
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.models.vits import Vits
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

# Use the FULL config from the checkpoint directory
config_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/config.json"
model_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/best_model.pth"

print("Loading configuration...")
config = VitsConfig()
config.load_json(config_path)

print("Initializing audio processor...")
ap = AudioProcessor.init_from_config(config)

print("Initializing tokenizer...")
tokenizer, config = TTSTokenizer.init_from_config(config)

print("Loading model...")
model = Vits(config, ap, tokenizer, speaker_manager=None)

checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
model.load_state_dict(checkpoint['model'])
model.eval()

print("[OK] Model loaded\n")

text = "Hello, this is a test of the trained voice model."
print(f"Generating: {text}")

with torch.no_grad():
    inputs = tokenizer.text_to_ids(text)
    x = torch.LongTensor(inputs).unsqueeze(0)
    outputs = model.inference(x)
    wav = outputs['model_outputs']

if isinstance(wav, torch.Tensor):
    wav = wav.cpu().numpy()

if wav.ndim > 1:
    wav = wav.squeeze()

sf.write("test_proper.wav", wav, 22050)

audio_duration = len(wav) / 22050
print(f"Generated: {audio_duration:.2f}s, {len(wav)} samples")
print(f"Saved to: test_proper.wav")
