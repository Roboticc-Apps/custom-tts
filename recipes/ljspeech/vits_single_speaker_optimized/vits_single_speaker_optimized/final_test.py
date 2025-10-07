"""Final inference test with trained model"""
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

# Use full config from checkpoint
config_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/config.json"
model_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/best_model.pth"

print("="*70)
print("VITS Model - Final Inference Test")
print("="*70)

print("\nLoading model...")
config = VitsConfig()
config.load_json(config_path)
ap = AudioProcessor.init_from_config(config)
tokenizer, config = TTSTokenizer.init_from_config(config)
model = Vits(config, ap, tokenizer, speaker_manager=None)
checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
model.load_state_dict(checkpoint['model'])
model.eval()

print(f"Model loaded (step {checkpoint['step']}, epoch {checkpoint['epoch']})\n")

# Test sentences
tests = [
    "Hello, this is a test of the trained voice model.",
    "The quick brown fox jumps over the lazy dog.",
    "Text to speech synthesis has improved dramatically in recent years.",
]

print("="*70)
print("Running inference tests...")
print("="*70)

total_time = 0
for i, text in enumerate(tests, 1):
    print(f"\n[Test {i}] {text}")

    start = time.time()
    with torch.no_grad():
        inputs = tokenizer.text_to_ids(text)
        x = torch.LongTensor(inputs).unsqueeze(0)
        outputs = model.inference(x)
        wav = outputs['model_outputs']

    elapsed = time.time() - start
    total_time += elapsed

    if isinstance(wav, torch.Tensor):
        wav = wav.cpu().numpy()
    if wav.ndim > 1:
        wav = wav.squeeze()

    output_file = f"final_test_{i}.wav"
    sf.write(output_file, wav, 22050)

    duration = len(wav) / 22050
    rtf = elapsed / duration

    print(f"  Audio: {duration:.2f}s | Inference: {elapsed:.2f}s | RTF: {rtf:.2f}x | Saved: {output_file}")

print("\n" + "="*70)
print(f"Summary: {len(tests)} samples, {total_time:.2f}s total")
print("="*70)
