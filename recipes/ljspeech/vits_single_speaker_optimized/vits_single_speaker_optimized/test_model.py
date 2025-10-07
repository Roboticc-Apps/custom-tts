"""
Quick test of trained VITS model
"""
import torch
import time
import soundfile as sf
import sys
import os

# Add parent to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.models.vits import Vits
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

print("=" * 70)
print("VITS Model Inference Test")
print("=" * 70)

# Load config
config_path = "config_small.json"
model_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/best_model.pth"

print(f"\nLoading configuration from {config_path}...")
config = VitsConfig()
config.load_json(config_path)

# Initialize audio processor
print("Initializing audio processor...")
ap = AudioProcessor.init_from_config(config)

# Initialize tokenizer
print("Initializing tokenizer...")
tokenizer, config = TTSTokenizer.init_from_config(config)

# Initialize model
print(f"Loading model from {model_path}...")
model = Vits(config, ap, tokenizer, speaker_manager=None)

# Load checkpoint
checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
model.load_state_dict(checkpoint['model'])
model.eval()

print("[OK] Model loaded successfully\n")

# Test sentences
test_texts = [
    "Hello, this is a test of the trained voice model.",
    "The quick brown fox jumps over the lazy dog.",
    "I'm testing the speed and quality of text to speech synthesis.",
]

print("=" * 70)
print("Running inference tests...")
print("=" * 70)

total_time = 0

for i, text in enumerate(test_texts, 1):
    print(f"\nTest {i}/{len(test_texts)}: {text}")

    start = time.time()

    # Inference
    with torch.no_grad():
        inputs = tokenizer.text_to_ids(text)
        x = torch.LongTensor(inputs).unsqueeze(0)

        # Generate audio
        outputs = model.inference(x)
        wav = outputs['model_outputs']

    elapsed = time.time() - start
    total_time += elapsed

    # Save audio
    output_file = f"test_output_{i}.wav"

    if isinstance(wav, torch.Tensor):
        wav = wav.cpu().numpy()

    # Ensure correct shape
    if wav.ndim > 1:
        wav = wav.squeeze()

    sf.write(output_file, wav, 22050)

    audio_duration = len(wav) / 22050
    rtf = elapsed / audio_duration

    print(f"  [OK] Generated {audio_duration:.2f}s of audio in {elapsed:.2f}s")
    print(f"  [OK] RTF (Real-Time Factor): {rtf:.3f}")
    print(f"  [OK] Saved to: {output_file}")

print()
print("=" * 70)
print("Summary")
print("=" * 70)
print(f"Total samples: {len(test_texts)}")
print(f"Total time: {total_time:.2f}s")
print(f"Average per sample: {total_time/len(test_texts):.2f}s")
print()
print("Generated files:")
for i in range(1, len(test_texts) + 1):
    print(f"  - test_output_{i}.wav")
print("=" * 70)
