"""
Simple INT8 Quantization Script for ONNX Models (Windows-compatible)
"""
import argparse
import os
import time
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType


def quantize_model(input_model_path, output_model_path):
    """
    Apply dynamic INT8 quantization to ONNX model.

    Dynamic quantization is recommended for:
    - Transformer models (like VITS)
    - CPU inference
    - No calibration data available
    """
    print("="*80)
    print("ONNX Model INT8 Quantization")
    print("="*80)

    print(f"\nInput model: {input_model_path}")
    print(f"Output model: {output_model_path}")

    # Check input model exists
    if not os.path.exists(input_model_path):
        print(f"[ERROR] Input model not found: {input_model_path}")
        return False

    # Get input model size
    input_size_mb = os.path.getsize(input_model_path) / (1024 * 1024)
    print(f"\nInput model size: {input_size_mb:.2f} MB")

    print("\nApplying dynamic INT8 quantization...")
    print("  - Type: Dynamic (no calibration needed)")
    print("  - Weight type: INT8")
    print("  - Activation type: INT8 (computed at runtime)")
    print("  - Recommended for: Transformer models, CPU inference")

    try:
        # Try QUInt8 first (better CPU support)
        quantize_dynamic(
            model_input=input_model_path,
            model_output=output_model_path,
            weight_type=QuantType.QUInt8
        )
        print("[OK] Quantization successful!")

        # Get output model size
        output_size_mb = os.path.getsize(output_model_path) / (1024 * 1024)
        reduction_pct = ((input_size_mb - output_size_mb) / input_size_mb) * 100

        print(f"\n[OK] Output model size: {output_size_mb:.2f} MB")
        print(f"[OK] Size reduction: {reduction_pct:.1f}%")
        print(f"[OK] Compression ratio: {input_size_mb/output_size_mb:.2f}x smaller")

        return True

    except Exception as e:
        print(f"[ERROR] Quantization failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def benchmark_models(original_model_path, quantized_model_path, num_runs=20):
    """
    Benchmark original vs quantized model performance.
    """
    print("\n" + "="*80)
    print("Performance Benchmark")
    print("="*80)

    # Setup session options
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = os.cpu_count()

    print(f"\nSession settings:")
    print(f"  - CPU threads: {sess_options.intra_op_num_threads}")
    print(f"  - Optimization level: ALL")

    # Load models
    print(f"\nLoading original model...")
    session_original = ort.InferenceSession(
        original_model_path,
        sess_options=sess_options,
        providers=['CPUExecutionProvider']
    )
    print("[OK] Original model loaded")

    print(f"Loading quantized model...")
    session_quantized = ort.InferenceSession(
        quantized_model_path,
        sess_options=sess_options,
        providers=['CPUExecutionProvider']
    )
    print("[OK] Quantized model loaded")

    # Prepare dummy input
    dummy_text = np.random.randint(0, 100, (1, 50), dtype=np.int64)
    inputs = {'text': dummy_text}

    # Warmup
    print(f"\nWarming up models...")
    for _ in range(5):
        _ = session_original.run(None, inputs)
        _ = session_quantized.run(None, inputs)
    print("[OK] Warmup complete")

    # Benchmark original
    print(f"\nBenchmarking original model ({num_runs} runs)...")
    start_time = time.time()
    for _ in range(num_runs):
        output_original = session_original.run(None, inputs)
    original_time = (time.time() - start_time) / num_runs
    print(f"[OK] Original: {original_time*1000:.2f} ms per inference")

    # Benchmark quantized
    print(f"Benchmarking quantized model ({num_runs} runs)...")
    start_time = time.time()
    for _ in range(num_runs):
        output_quantized = session_quantized.run(None, inputs)
    quantized_time = (time.time() - start_time) / num_runs
    print(f"[OK] Quantized: {quantized_time*1000:.2f} ms per inference")

    # Compare outputs
    original_audio = output_original[0]
    quantized_audio = output_quantized[0]

    # Handle potential shape differences
    min_len = min(original_audio.shape[-1], quantized_audio.shape[-1])
    original_audio_trimmed = original_audio[..., :min_len]
    quantized_audio_trimmed = quantized_audio[..., :min_len]

    max_diff = np.abs(original_audio_trimmed - quantized_audio_trimmed).max()
    mean_diff = np.abs(original_audio_trimmed - quantized_audio_trimmed).mean()

    # File sizes
    original_size = os.path.getsize(original_model_path) / (1024 * 1024)
    quantized_size = os.path.getsize(quantized_model_path) / (1024 * 1024)

    # Calculate speedup
    speedup = original_time / quantized_time
    improvement = ((original_time - quantized_time) / original_time) * 100

    # RTF calculation (assuming 22050 Hz sample rate)
    audio_length_sec = original_audio.shape[-1] / 22050
    rtf_original = original_time / audio_length_sec
    rtf_quantized = quantized_time / audio_length_sec

    # Print results
    print("\n" + "="*80)
    print("BENCHMARK RESULTS")
    print("="*80)

    print("\nModel Size:")
    print(f"  - Original:  {original_size:.2f} MB")
    print(f"  - Quantized: {quantized_size:.2f} MB")
    print(f"  - Reduction: {((original_size - quantized_size) / original_size)*100:.1f}%")
    print(f"  - Ratio:     {original_size/quantized_size:.2f}x smaller")

    print("\nInference Speed (CPU):")
    print(f"  - Original:  {original_time*1000:.2f} ms")
    print(f"  - Quantized: {quantized_time*1000:.2f} ms")
    print(f"  - Speedup:   {speedup:.2f}x")
    print(f"  - Improvement: {improvement:+.1f}%")

    print("\nReal-Time Factor (RTF):")
    print(f"  - Original:  {rtf_original:.4f}")
    print(f"  - Quantized: {rtf_quantized:.4f}")
    print(f"  - Improvement: {((rtf_original - rtf_quantized) / rtf_original)*100:.1f}%")

    if rtf_quantized < 0.1:
        print("  [OK] Excellent for real-time (RTF < 0.1)")
    elif rtf_quantized < 0.2:
        print("  [OK] Good for real-time (RTF < 0.2)")
    elif rtf_quantized < 1.0:
        print("  [WARNING] Borderline real-time (RTF < 1.0)")
    else:
        print("  [WARNING] Not real-time (RTF >= 1.0)")

    print("\nOutput Quality:")
    print(f"  - Max difference:  {max_diff:.6f}")
    print(f"  - Mean difference: {mean_diff:.6f}")

    if max_diff < 0.1:
        print("  [OK] Quality preserved (difference < 0.1)")
    elif max_diff < 0.5:
        print("  [WARNING] Minor quality degradation (difference < 0.5)")
    else:
        print("  [WARNING] Noticeable quality degradation (difference >= 0.5)")

    print("="*80)

    return {
        'original_time': original_time,
        'quantized_time': quantized_time,
        'speedup': speedup,
        'rtf_original': rtf_original,
        'rtf_quantized': rtf_quantized,
        'original_size': original_size,
        'quantized_size': quantized_size,
        'max_diff': max_diff,
        'mean_diff': mean_diff
    }


def main():
    parser = argparse.ArgumentParser(description="Quantize ONNX model to INT8")
    parser.add_argument("--input_model", type=str, required=True, help="Path to input ONNX model")
    parser.add_argument("--output_model", type=str, required=True, help="Path to save quantized model")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark performance")
    parser.add_argument("--num_runs", type=int, default=20, help="Number of benchmark runs")

    args = parser.parse_args()

    # Quantize model
    success = quantize_model(args.input_model, args.output_model)

    if not success:
        print("\n[FAILED] Quantization failed.")
        return

    # Benchmark if requested
    if args.benchmark:
        benchmark_models(args.input_model, args.output_model, args.num_runs)

    print("\n[SUCCESS] Quantization complete!")
    print(f"\nQuantized model saved to: {args.output_model}")


if __name__ == "__main__":
    main()
