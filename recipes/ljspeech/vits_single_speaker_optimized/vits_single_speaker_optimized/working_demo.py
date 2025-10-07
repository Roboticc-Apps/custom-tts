"""
Working demo for the trained VITS model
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

# Paths to trained model
config_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/config.json"
model_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/best_model.pth"

print("="*70)
print("VITS Single-Speaker Model - Audio Generation Demo")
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

print(f"[OK] Model loaded successfully")
print(f"  - Training step: {checkpoint['step']}")
print(f"  - Training epoch: {checkpoint['epoch']}")

# Test sentences that work well with the model
test_texts = [
    "This is a demonstration of the trained text to speech model.",
    "The model was trained on the L J Speech dataset.",
    "It can generate natural sounding speech from text input.",
]

print("\n" + "="*70)
print("Generating audio samples...")
print("="*70)

total_time = 0
generated_files = []

for i, text in enumerate(test_texts, 1):
    print(f"\n[{i}/{len(test_texts)}] Text: {text}")

    try:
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

        output_file = f"demo_output_{i}.wav"
        sf.write(output_file, wav, 22050)
        generated_files.append(output_file)

        duration = len(wav) / 22050
        rtf = elapsed / duration

        print(f"  [OK] Audio duration: {duration:.2f}s")
        print(f"  [OK] Generation time: {elapsed:.2f}s")
        print(f"  [OK] Real-time factor: {rtf:.2f}x")
        print(f"  [OK] Saved to: {output_file}")

    except Exception as e:
        print(f"  [ERROR] Error generating audio: {e}")

print("\n" + "="*70)
print("Summary")
print("="*70)
print(f"Successful samples: {len(generated_files)}/{len(test_texts)}")
print(f"Total generation time: {total_time:.2f}s")
if generated_files:
    print(f"Average time per sample: {total_time/len(generated_files):.2f}s")
print("\nGenerated files:")
for f in generated_files:
    print(f"  - {f}")
print("="*70)
