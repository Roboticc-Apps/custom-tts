"""
Quick inference test script for trained VITS model
Tests speed and generates sample audio
"""
import time
import torch
from TTS.api import TTS

# Test sentences
test_sentences = [
    "Hello, this is a test of the trained voice model.",
    "The quick brown fox jumps over the lazy dog.",
    "I'm testing the speed and quality of text to speech synthesis.",
]

print("Loading model...")
start_load = time.time()

# Initialize TTS with the best model
tts = TTS(
    model_path="vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/best_model.pth",
    config_path="config_small.json",
    gpu=False  # Test on CPU for realistic inference
)

load_time = time.time() - start_load
print(f"✓ Model loaded in {load_time:.2f} seconds")
print()

# Test inference speed
print("=" * 60)
print("Testing Inference Speed (CPU)")
print("=" * 60)

total_audio_length = 0
total_inference_time = 0

for i, text in enumerate(test_sentences, 1):
    print(f"\nTest {i}: {text[:50]}...")

    # Measure inference time
    start = time.time()
    wav = tts.tts(text)
    inference_time = time.time() - start

    # Calculate audio length
    audio_length = len(wav) / 22050  # sample rate is 22050 Hz
    rtf = inference_time / audio_length

    total_audio_length += audio_length
    total_inference_time += inference_time

    # Save audio file
    output_file = f"test_output_{i}.wav"
    tts.tts_to_file(text=text, file_path=output_file)

    print(f"  ✓ Generated {audio_length:.2f}s of audio in {inference_time:.2f}s")
    print(f"  ✓ RTF (Real-Time Factor): {rtf:.3f}")
    print(f"  ✓ Saved to: {output_file}")

print()
print("=" * 60)
print("Summary")
print("=" * 60)
overall_rtf = total_inference_time / total_audio_length
print(f"Total audio generated: {total_audio_length:.2f} seconds")
print(f"Total inference time: {total_inference_time:.2f} seconds")
print(f"Average RTF: {overall_rtf:.3f}")
print()

if overall_rtf < 1.0:
    print(f"✓ REAL-TIME CAPABLE! ({1/overall_rtf:.1f}x faster than real-time)")
else:
    print(f"⚠ Not quite real-time ({overall_rtf:.2f}x slower than real-time)")

print()
print("Audio files generated:")
for i in range(1, len(test_sentences) + 1):
    print(f"  - test_output_{i}.wav")
