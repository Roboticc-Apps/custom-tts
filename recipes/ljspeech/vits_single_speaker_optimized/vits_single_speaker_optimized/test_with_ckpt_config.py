"""
Test using config from checkpoint itself
"""
import torch
import soundfile as sf
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from TTS.tts.models.vits import Vits
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

model_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/best_model.pth"

print("Loading checkpoint...")
checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

# Use config from checkpoint
config = checkpoint['config']
print(f"Using config from checkpoint (step {checkpoint['step']}, epoch {checkpoint['epoch']})")

print("Initializing audio processor...")
ap = AudioProcessor.init_from_config(config)

print("Initializing tokenizer...")
tokenizer, config = TTSTokenizer.init_from_config(config)

print("Loading model...")
model = Vits(config, ap, tokenizer, speaker_manager=None)
model.load_state_dict(checkpoint['model'])
model.eval()

print("[OK] Model loaded\n")

text = "Hello, this is a test of the trained voice model."
print(f"Generating: {text}")

with torch.no_grad():
    inputs = tokenizer.text_to_ids(text)
    x = torch.LongTensor(inputs).unsqueeze(0)
    print(f"Input shape: {x.shape}, tokens: {x.shape[1]}")
    outputs = model.inference(x)
    wav = outputs['model_outputs']

if isinstance(wav, torch.Tensor):
    wav = wav.cpu().numpy()

if wav.ndim > 1:
    wav = wav.squeeze()

sf.write("test_ckpt_config.wav", wav, 22050)

audio_duration = len(wav) / 22050
print(f"Generated: {audio_duration:.2f}s, {len(wav)} samples")
print(f"Saved to: test_ckpt_config.wav")
