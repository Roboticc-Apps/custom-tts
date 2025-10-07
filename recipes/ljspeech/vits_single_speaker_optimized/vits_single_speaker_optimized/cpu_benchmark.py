"""
CPU Inference Benchmark for VITS Model
Tests inference speed on CPU with detailed timing metrics
"""
import torch
import time
import soundfile as sf
import sys
import os

# Force CPU usage
torch.set_num_threads(8)  # Adjust based on CPU cores available

# Add parent to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.models.vits import Vits
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

print("=" * 80)
print("CPU INFERENCE BENCHMARK - VITS Model")
print("=" * 80)

# Check CPU info
print("\nCPU Configuration:")
print(f"  PyTorch threads: {torch.get_num_threads()}")
print(f"  Device: CPU (forced)")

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
print(f"Loading model from checkpoint...")
model = Vits(config, ap, tokenizer, speaker_manager=None)

# Load checkpoint - FORCE CPU
load_start = time.time()
checkpoint = torch.load(model_path, map_location='cpu')
model.load_state_dict(checkpoint['model'])
model.eval()
model = model.to('cpu')  # Ensure CPU
load_time = time.time() - load_start

print(f"✓ Model loaded in {load_time:.2f}s")

# Test sentences of varying lengths
test_texts = [
    "Hello world.",  # Short
    "The quick brown fox jumps over the lazy dog.",  # Medium
    "This is a longer sentence to test the inference speed on CPU with more complex text.",  # Long
    "Testing real-time factor with various sentence lengths is important for benchmarking.",  # Long
    "Artificial intelligence and machine learning have revolutionized the field of speech synthesis.",  # Very long
]

print("\n" + "=" * 80)
print("RUNNING CPU INFERENCE BENCHMARK")
print("=" * 80)

results = []

for i, text in enumerate(test_texts, 1):
    print(f"\n[Test {i}/{len(test_texts)}]")
    print(f"Text: \"{text}\"")
    print(f"Length: {len(text)} characters")

    # Warm-up run (first inference is often slower)
    if i == 1:
        print("(Running warm-up inference...)")
        with torch.no_grad():
            inputs = tokenizer.text_to_ids(text)
            x = torch.LongTensor(inputs).unsqueeze(0)
            _ = model.inference(x)

    # Timed inference
    start = time.time()

    with torch.no_grad():
        inputs = tokenizer.text_to_ids(text)
        x = torch.LongTensor(inputs).unsqueeze(0)

        # Generate audio
        outputs = model.inference(x)
        wav = outputs['model_outputs']

    inference_time = time.time() - start

    # Process audio
    if isinstance(wav, torch.Tensor):
        wav = wav.cpu().numpy()

    if wav.ndim > 1:
        wav = wav.squeeze()

    # Calculate metrics
    audio_duration = len(wav) / 22050
    rtf = inference_time / audio_duration
    speed_multiplier = 1 / rtf

    results.append({
        'text': text,
        'chars': len(text),
        'audio_duration': audio_duration,
        'inference_time': inference_time,
        'rtf': rtf,
        'speed': speed_multiplier
    })

    # Save audio
    output_file = f"cpu_benchmark_{i}.wav"
    sf.write(output_file, wav, 22050)

    print(f"  Audio duration: {audio_duration:.2f}s")
    print(f"  Inference time: {inference_time:.3f}s")
    print(f"  RTF (Real-Time Factor): {rtf:.3f}x")
    print(f"  Speed: {speed_multiplier:.2f}x realtime")
    print(f"  Saved: {output_file}")

# Summary
print("\n" + "=" * 80)
print("BENCHMARK SUMMARY")
print("=" * 80)

total_audio = sum(r['audio_duration'] for r in results)
total_inference = sum(r['inference_time'] for r in results)
avg_rtf = sum(r['rtf'] for r in results) / len(results)
avg_speed = sum(r['speed'] for r in results) / len(results)

print(f"\nTotal samples: {len(results)}")
print(f"Total audio generated: {total_audio:.2f}s")
print(f"Total inference time: {total_inference:.2f}s")
print(f"\nAverage RTF: {avg_rtf:.3f}x")
print(f"Average speed: {avg_speed:.2f}x realtime")

print("\nInterpretation:")
if avg_rtf < 1.0:
    print(f"  ✓ FASTER than realtime ({avg_speed:.1f}x speed)")
    print(f"  ✓ Can generate audio {avg_speed:.1f}x faster than it plays")
else:
    print(f"  ✗ SLOWER than realtime ({avg_speed:.1f}x speed)")
    print(f"  ✗ Takes {avg_rtf:.1f}x longer to generate than audio duration")

print("\nPer-sentence breakdown:")
print("-" * 80)
print(f"{'Length':<8} {'Audio':<10} {'Inference':<12} {'RTF':<10} {'Speed':<10}")
print("-" * 80)
for r in results:
    print(f"{r['chars']:<8} {r['audio_duration']:<10.2f} {r['inference_time']:<12.3f} {r['rtf']:<10.3f} {r['speed']:<10.2f}x")

print("\n" + "=" * 80)
print("Generated audio files:")
for i in range(1, len(test_texts) + 1):
    print(f"  - cpu_benchmark_{i}.wav")
print("=" * 80)
