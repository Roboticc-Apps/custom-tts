"""
Model Quantization Script for VITS ONNX Models
==============================================

This script quantizes an ONNX VITS model to INT8 for:
- 2-4x faster CPU inference
- 4x smaller model size
- Minimal quality degradation
- Better cache utilization

Usage:
    python recipes/ljspeech/vits_single_speaker_optimized/quantize_model.py \\
        --input_model path/to/model.onnx \\
        --output_model path/to/model_quantized.onnx \\
        --calibration_dataset path/to/LJSpeech-1.1/metadata.csv

The script uses Intel Neural Compressor or ONNX Runtime quantization.

Requirements:
    pip install onnxruntime onnx neural-compressor
"""

import argparse
import os
import time
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_dynamic,
    quantize_static,
    QuantType,
    QuantFormat,
    CalibrationDataReader
)


class TextCalibrationDataReader(CalibrationDataReader):
    """
    Calibration data reader for text-to-speech models.
    Loads text samples and generates inputs for calibration.
    """

    def __init__(self, calibration_texts, max_samples=100):
        """
        Args:
            calibration_texts: List of text strings
            max_samples: Maximum number of samples to use
        """
        self.texts = calibration_texts[:max_samples]
        self.current_index = 0

        # Simple character to ID mapping (simplified)
        self.char_to_id = {chr(i): i for i in range(32, 127)}

    def get_next(self):
        """Get next calibration sample."""
        if self.current_index >= len(self.texts):
            return None

        text = self.texts[self.current_index]
        self.current_index += 1

        # Convert text to IDs
        text_ids = [self.char_to_id.get(c, 0) for c in text[:100]]  # Max 100 chars
        text_ids = text_ids + [0] * (100 - len(text_ids))  # Pad to 100

        # Create inputs
        inputs = {
            'text': np.array([text_ids], dtype=np.int64),
            'text_lengths': np.array([len(text_ids)], dtype=np.int64)
        }

        return inputs


def load_calibration_texts(metadata_path, num_samples=100):
    """
    Load text samples from LJSpeech metadata for calibration.

    Args:
        metadata_path: Path to metadata.csv
        num_samples: Number of samples to load

    Returns:
        List of text strings
    """
    texts = []

    if not os.path.exists(metadata_path):
        print(f"⚠ Metadata file not found: {metadata_path}")
        print(f"📝 Using default calibration texts...")
        # Default texts if metadata not available
        return [
            "The quick brown fox jumps over the lazy dog.",
            "Pack my box with five dozen liquor jugs.",
            "How razorback jumping frogs can level six piqued gymnasts.",
            "Testing text to speech synthesis with various sentences.",
            "The five boxing wizards jump quickly.",
            "Sphinx of black quartz, judge my vow.",
            "Two driven jocks help fax my big quiz.",
            "Five quacking zephyrs jolt my wax bed.",
            "The jay, pig, fox, zebra and my wolves quack!",
            "Sympathizing would fix Quaker objectives."
        ] * 10  # Repeat to get 100 samples

    print(f"📂 Loading calibration texts from: {metadata_path}")
    with open(metadata_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= num_samples:
                break
            parts = line.strip().split('|')
            if len(parts) >= 3:
                texts.append(parts[2])  # Normalized text

    print(f"✓ Loaded {len(texts)} calibration samples")
    return texts


def quantize_model_dynamic(input_model_path, output_model_path):
    """
    Apply dynamic quantization (fastest, no calibration needed).

    Args:
        input_model_path: Path to input ONNX model
        output_model_path: Path to save quantized model
    """
    print("\n🔄 Applying dynamic INT8 quantization...")
    print("  - Type: Dynamic (no calibration needed)")
    print("  - Weight type: INT8")
    print("  - Activation type: INT8 (computed at runtime)")

    try:
        quantize_dynamic(
            model_input=input_model_path,
            model_output=output_model_path,
            weight_type=QuantType.QInt8,
            optimize_model=True,
            extra_options={'EnableSubgraph': True}
        )
        print("✓ Dynamic quantization successful!")
        return True
    except Exception as e:
        print(f"❌ Dynamic quantization failed: {e}")
        return False


def quantize_model_static(input_model_path, output_model_path, calibration_reader):
    """
    Apply static quantization (better quality, requires calibration).

    Args:
        input_model_path: Path to input ONNX model
        output_model_path: Path to save quantized model
        calibration_reader: CalibrationDataReader instance
    """
    print("\n🔄 Applying static INT8 quantization...")
    print("  - Type: Static (with calibration)")
    print("  - Weight type: INT8")
    print("  - Activation type: INT8 (calibrated)")

    try:
        quantize_static(
            model_input=input_model_path,
            model_output=output_model_path,
            calibration_data_reader=calibration_reader,
            quant_format=QuantFormat.QDQ,
            weight_type=QuantType.QInt8,
            optimize_model=True,
            extra_options={'EnableSubgraph': True}
        )
        print("✓ Static quantization successful!")
        return True
    except Exception as e:
        print(f"❌ Static quantization failed: {e}")
        return False


def benchmark_models(original_model_path, quantized_model_path, num_runs=20):
    """
    Benchmark original vs quantized model.

    Args:
        original_model_path: Path to original ONNX model
        quantized_model_path: Path to quantized ONNX model
        num_runs: Number of inference runs for benchmarking
    """
    print("\n📊 Benchmarking models...")

    # Setup session options
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = os.cpu_count()

    # Load models
    print("  Loading original model...")
    session_original = ort.InferenceSession(
        original_model_path,
        sess_options=sess_options,
        providers=['CPUExecutionProvider']
    )

    print("  Loading quantized model...")
    session_quantized = ort.InferenceSession(
        quantized_model_path,
        sess_options=sess_options,
        providers=['CPUExecutionProvider']
    )

    # Prepare dummy input
    dummy_text = np.random.randint(0, 100, (1, 50), dtype=np.int64)
    dummy_text_lengths = np.array([50], dtype=np.int64)

    inputs = {
        'text': dummy_text,
        'text_lengths': dummy_text_lengths
    }

    # Warmup
    print("  Warming up...")
    for _ in range(5):
        _ = session_original.run(None, inputs)
        _ = session_quantized.run(None, inputs)

    # Benchmark original
    print(f"  Benchmarking original model ({num_runs} runs)...")
    start_time = time.time()
    for _ in range(num_runs):
        output_original = session_original.run(None, inputs)
    original_time = (time.time() - start_time) / num_runs

    # Benchmark quantized
    print(f"  Benchmarking quantized model ({num_runs} runs)...")
    start_time = time.time()
    for _ in range(num_runs):
        output_quantized = session_quantized.run(None, inputs)
    quantized_time = (time.time() - start_time) / num_runs

    # Compare outputs
    original_audio = output_original[0]
    quantized_audio = output_quantized[0]

    max_diff = np.abs(original_audio - quantized_audio).max()
    mean_diff = np.abs(original_audio - quantized_audio).mean()

    # File sizes
    original_size = os.path.getsize(original_model_path) / (1024 * 1024)
    quantized_size = os.path.getsize(quantized_model_path) / (1024 * 1024)

    # Print results
    print("\n" + "=" * 80)
    print("📊 BENCHMARK RESULTS")
    print("=" * 80)

    print("\n📏 Model Size:")
    print(f"  - Original:  {original_size:.2f} MB")
    print(f"  - Quantized: {quantized_size:.2f} MB")
    print(f"  - Reduction: {(1 - quantized_size/original_size)*100:.1f}%")
    print(f"  - Ratio:     {original_size/quantized_size:.2f}x smaller")

    print("\n⚡ Inference Speed (CPU):")
    print(f"  - Original:  {original_time*1000:.2f} ms")
    print(f"  - Quantized: {quantized_time*1000:.2f} ms")
    print(f"  - Speedup:   {original_time/quantized_time:.2f}x")
    print(f"  - Improvement: {(1 - quantized_time/original_time)*100:+.1f}%")

    print("\n🎯 Output Quality:")
    print(f"  - Max difference:  {max_diff:.6f}")
    print(f"  - Mean difference: {mean_diff:.6f}")
    if max_diff < 0.1:
        print(f"  ✓ Quality preserved (difference < 0.1)")
    elif max_diff < 0.5:
        print(f"  ⚠ Minor quality degradation (difference < 0.5)")
    else:
        print(f"  ⚠ Noticeable quality degradation (difference >= 0.5)")

    # RTF calculation (assuming 22050 Hz sample rate, 256 hop length)
    audio_length_sec = original_audio.shape[-1] / (22050 / 256)
    rtf_original = original_time / audio_length_sec
    rtf_quantized = quantized_time / audio_length_sec

    print("\n⏱ Real-Time Factor (RTF):")
    print(f"  - Original:  {rtf_original:.4f}")
    print(f"  - Quantized: {rtf_quantized:.4f}")
    if rtf_quantized < 0.1:
        print(f"  ✓ Excellent for real-time (RTF < 0.1)")
    elif rtf_quantized < 0.2:
        print(f"  ✓ Good for real-time (RTF < 0.2)")
    elif rtf_quantized < 1.0:
        print(f"  ⚠ Borderline real-time (RTF < 1.0)")
    else:
        print(f"  ❌ Not real-time (RTF >= 1.0)")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Quantize ONNX VITS model to INT8")
    parser.add_argument(
        "--input_model",
        type=str,
        required=True,
        help="Path to input ONNX model"
    )
    parser.add_argument(
        "--output_model",
        type=str,
        default=None,
        help="Path to save quantized model (default: input_model_quantized.onnx)"
    )
    parser.add_argument(
        "--quantization_mode",
        type=str,
        default="dynamic",
        choices=["dynamic", "static"],
        help="Quantization mode: dynamic (faster, no calibration) or static (better quality, needs calibration)"
    )
    parser.add_argument(
        "--calibration_dataset",
        type=str,
        default=None,
        help="Path to calibration dataset (metadata.csv) for static quantization"
    )
    parser.add_argument(
        "--num_calibration_samples",
        type=int,
        default=100,
        help="Number of calibration samples to use (default: 100)"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Benchmark original vs quantized model"
    )

    args = parser.parse_args()

    # Validate inputs
    if not os.path.exists(args.input_model):
        print(f"❌ Input model not found: {args.input_model}")
        return

    # Set output path
    if args.output_model is None:
        base_name = os.path.splitext(args.input_model)[0]
        args.output_model = f"{base_name}_quantized.onnx"

    # Create output directory
    os.makedirs(os.path.dirname(args.output_model) or '.', exist_ok=True)

    print("=" * 80)
    print("🔧 ONNX Model Quantization")
    print("=" * 80)
    print(f"\n📂 Input model:  {args.input_model}")
    print(f"📂 Output model: {args.output_model}")
    print(f"🔧 Mode:         {args.quantization_mode}")

    # Quantize
    if args.quantization_mode == "dynamic":
        success = quantize_model_dynamic(args.input_model, args.output_model)
    else:  # static
        # Load calibration data
        calibration_texts = load_calibration_texts(
            args.calibration_dataset,
            args.num_calibration_samples
        )
        calibration_reader = TextCalibrationDataReader(calibration_texts)

        success = quantize_model_static(
            args.input_model,
            args.output_model,
            calibration_reader
        )

    if not success:
        print("\n❌ Quantization failed!")
        return

    # Verify quantized model
    print("\n🔍 Verifying quantized model...")
    try:
        quantized_model = onnx.load(args.output_model)
        onnx.checker.check_model(quantized_model)
        print("✓ Quantized model is valid")
    except Exception as e:
        print(f"❌ Quantized model validation failed: {e}")
        return

    # Benchmark if requested
    if args.benchmark:
        benchmark_models(args.input_model, args.output_model)

    print("\n✅ Quantization complete!")
    print(f"\n📁 Quantized model saved to: {args.output_model}")
    print("\n✨ Ready for deployment!")
    print("\nNext steps:")
    print(f"  1. Test: python inference_streaming.py --onnx_model {args.output_model}")
    print(f"  2. Deploy with ONNX Runtime on CPU")


if __name__ == "__main__":
    main()