"""
Quick audio test - generates 3 samples and measures speed
"""
import os
import time
import subprocess

# Test sentences
tests = [
    ("Hello, this is a test of the trained voice model.", "test1.wav"),
    ("The quick brown fox jumps over the lazy dog.", "test2.wav"),
    ("I'm testing the speed and quality of text to speech synthesis on CPU.", "test3.wav"),
]

checkpoint = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/best_model.pth"

print("=" * 70)
print("VITS Model Audio Test")
print("=" * 70)
print(f"Model: {checkpoint}")
print(f"Running on: CPU")
print()

total_time = 0

for i, (text, output) in enumerate(tests, 1):
    print(f"Test {i}/3: {text[:50]}...")

    start = time.time()

    cmd = [
        "python", "demo.py",
        "--checkpoint", checkpoint,
        "--text", text,
        "--output", output
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    elapsed = time.time() - start
    total_time += elapsed

    if result.returncode == 0:
        # Get file size
        if os.path.exists(output):
            size_kb = os.path.getsize(output) / 1024
            print(f"  ✓ Generated in {elapsed:.2f}s ({size_kb:.1f} KB)")
            print(f"  ✓ Saved: {output}")
        else:
            print(f"  ⚠ Completed but file not found")
    else:
        print(f"  ✗ Failed: {result.stderr[:100]}")

    print()

print("=" * 70)
print(f"Total time: {total_time:.2f}s for {len(tests)} samples")
print(f"Average: {total_time/len(tests):.2f}s per sample")
print()
print("Audio files generated:")
for _, output in tests:
    if os.path.exists(output):
        print(f"  ✓ {output}")
print("=" * 70)
