"""
Simple Demo Script for Optimized VITS TTS
=========================================

This is a simple demo script to quickly test the trained model.

Usage:
    python demo.py --checkpoint best_model.pth
"""

import argparse
import sys
import os

# Add TTS to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from TTS.api import TTS

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--text", type=str, default="Hello, this is a test of the optimized single-speaker text to speech system.", help="Text to synthesize")
    parser.add_argument("--output", type=str, default="output.wav", help="Output file path")
    args = parser.parse_args()

    print("=" * 80)
    print("🎙️  Optimized VITS TTS Demo")
    print("=" * 80)

    # Get paths
    config_path = os.path.join(os.path.dirname(__file__), "config_small.json")

    print(f"\n📂 Loading model...")
    print(f"  - Checkpoint: {args.checkpoint}")
    print(f"  - Config: {config_path}")

    # Initialize TTS
    tts = TTS(
        model_path=args.checkpoint,
        config_path=config_path,
        progress_bar=False,
        gpu=False
    )

    print(f"✓ Model loaded\n")
    print(f"💬 Text: {args.text}\n")
    print(f"🔄 Synthesizing...")

    # Synthesize
    import time
    start = time.time()

    tts.tts_to_file(
        text=args.text,
        file_path=args.output
    )

    elapsed = time.time() - start

    print(f"✓ Done in {elapsed:.2f}s")
    print(f"💾 Saved to: {args.output}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()