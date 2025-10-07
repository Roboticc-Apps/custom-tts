"""
ONNX Export Script for Optimized VITS Model
===========================================

This script exports a trained PyTorch VITS model to ONNX format for:
- Faster CPU inference (~10% improvement)
- Better optimization opportunities
- Cross-platform deployment
- Integration with ONNX Runtime

Usage:
    python recipes/ljspeech/vits_single_speaker_optimized/export_onnx.py \\
        --checkpoint_path path/to/best_model.pth \\
        --config_path path/to/config.json \\
        --output_path path/to/model.onnx

The script will:
1. Load the trained PyTorch model
2. Create dummy inputs with proper shapes
3. Export to ONNX with optimization
4. Validate the exported model
5. Benchmark PyTorch vs ONNX inference
"""

import argparse
import os
import time
import json

import numpy as np
import torch
import onnx
import onnxruntime as ort

from TTS.config import load_config
from TTS.tts.models import setup_model
from TTS.utils.io import load_checkpoint


def export_to_onnx(
    checkpoint_path,
    config_path,
    output_path,
    opset_version=13,
    optimize=True,
    test_inference=True
):
    """
    Export VITS model to ONNX format.

    Args:
        checkpoint_path: Path to trained model checkpoint
        config_path: Path to model config file
        output_path: Path to save ONNX model
        opset_version: ONNX opset version (13 recommended for CPU)
        optimize: Whether to apply ONNX optimization
        test_inference: Whether to test inference after export
    """
    print("=" * 80)
    print("🔄 Exporting VITS Model to ONNX")
    print("=" * 80)

    # Load config
    print(f"\n📂 Loading config from: {config_path}")
    config = load_config(config_path)

    # Initialize model
    print(f"🔧 Initializing model...")
    model = setup_model(config)

    # Load checkpoint
    print(f"📥 Loading checkpoint from: {checkpoint_path}")
    checkpoint = load_checkpoint(model, checkpoint_path)
    model.eval()

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Model parameters: {total_params:,}")

    # Prepare dummy inputs for export
    print(f"\n🎯 Preparing dummy inputs...")

    # Text input (batch_size=1, sequence_length=50)
    dummy_text = torch.randint(0, 100, (1, 50), dtype=torch.long)
    dummy_text_lengths = torch.tensor([50], dtype=torch.long)

    # Speaker IDs (None for single-speaker)
    dummy_speaker_ids = None

    # Language IDs (None for single-language)
    dummy_language_ids = None

    # D-vectors (None if not used)
    dummy_d_vectors = None

    # Create aux_input dictionary
    aux_input = {
        "x_lengths": dummy_text_lengths,
        "d_vectors": dummy_d_vectors,
        "speaker_ids": dummy_speaker_ids,
        "language_ids": dummy_language_ids,
        "durations": None
    }

    print(f"✓ Input shapes:")
    print(f"  - Text: {dummy_text.shape}")
    print(f"  - Text lengths: {dummy_text_lengths.shape}")

    # Test forward pass with PyTorch
    print(f"\n🧪 Testing PyTorch forward pass...")
    with torch.no_grad():
        # Warmup
        for _ in range(3):
            _ = model.inference(dummy_text, aux_input)

        # Benchmark
        start_time = time.time()
        num_runs = 10
        for _ in range(num_runs):
            pytorch_output = model.inference(dummy_text, aux_input)
        pytorch_time = (time.time() - start_time) / num_runs

    print(f"✓ PyTorch inference time: {pytorch_time*1000:.2f} ms")
    print(f"✓ Output waveform shape: {pytorch_output['model_outputs'].shape}")

    # Export to ONNX
    print(f"\n📤 Exporting to ONNX...")
    print(f"  - Opset version: {opset_version}")
    print(f"  - Output path: {output_path}")

    # Define input and output names
    input_names = ['text', 'text_lengths']
    output_names = ['waveform']

    # Dynamic axes for variable length inputs
    dynamic_axes = {
        'text': {0: 'batch_size', 1: 'sequence_length'},
        'text_lengths': {0: 'batch_size'},
        'waveform': {0: 'batch_size', 2: 'audio_length'}
    }

    try:
        # Create a wrapper model for ONNX export
        class VitsONNXWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, text, text_lengths):
                aux_input = {
                    "x_lengths": text_lengths,
                    "d_vectors": None,
                    "speaker_ids": None,
                    "language_ids": None,
                    "durations": None
                }
                outputs = self.model.inference(text, aux_input)
                return outputs["model_outputs"]

        wrapped_model = VitsONNXWrapper(model)
        wrapped_model.eval()

        # Export
        torch.onnx.export(
            wrapped_model,
            (dummy_text, dummy_text_lengths),
            output_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=optimize,
            verbose=False,
            export_params=True
        )

        print(f"✓ ONNX export successful!")

    except Exception as e:
        print(f"❌ Error during ONNX export: {e}")
        return False

    # Validate ONNX model
    print(f"\n🔍 Validating ONNX model...")
    try:
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print(f"✓ ONNX model is valid")

        # Print model info
        print(f"✓ ONNX model info:")
        print(f"  - IR version: {onnx_model.ir_version}")
        print(f"  - Producer: {onnx_model.producer_name}")
        print(f"  - Opset version: {opset_version}")

        # Get file size
        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  - File size: {file_size_mb:.2f} MB")

    except Exception as e:
        print(f"❌ ONNX validation failed: {e}")
        return False

    # Test ONNX inference
    if test_inference:
        print(f"\n🧪 Testing ONNX inference...")
        try:
            # Create ONNX Runtime session
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.intra_op_num_threads = os.cpu_count()

            session = ort.InferenceSession(
                output_path,
                sess_options=sess_options,
                providers=['CPUExecutionProvider']
            )

            print(f"✓ ONNX Runtime session created")
            print(f"  - Execution providers: {session.get_providers()}")
            print(f"  - Intra-op threads: {sess_options.intra_op_num_threads}")

            # Prepare inputs
            ort_inputs = {
                'text': dummy_text.numpy(),
                'text_lengths': dummy_text_lengths.numpy()
            }

            # Warmup
            for _ in range(3):
                _ = session.run(None, ort_inputs)

            # Benchmark
            start_time = time.time()
            for _ in range(num_runs):
                ort_outputs = session.run(None, ort_inputs)
            onnx_time = (time.time() - start_time) / num_runs

            print(f"✓ ONNX inference time: {onnx_time*1000:.2f} ms")
            print(f"✓ Output waveform shape: {ort_outputs[0].shape}")

            # Compare outputs
            pytorch_audio = pytorch_output['model_outputs'].cpu().numpy()
            onnx_audio = ort_outputs[0]

            # Compute difference
            max_diff = np.abs(pytorch_audio - onnx_audio).max()
            mean_diff = np.abs(pytorch_audio - onnx_audio).mean()

            print(f"\n📊 Output comparison:")
            print(f"  - Max difference: {max_diff:.6f}")
            print(f"  - Mean difference: {mean_diff:.6f}")

            if max_diff < 0.01:
                print(f"  ✓ Outputs match within tolerance")
            else:
                print(f"  ⚠ Large difference detected, may need verification")

            # Performance comparison
            speedup = pytorch_time / onnx_time
            improvement = ((pytorch_time - onnx_time) / pytorch_time) * 100

            print(f"\n⚡ Performance comparison:")
            print(f"  - PyTorch: {pytorch_time*1000:.2f} ms")
            print(f"  - ONNX: {onnx_time*1000:.2f} ms")
            print(f"  - Speedup: {speedup:.2f}x")
            print(f"  - Improvement: {improvement:+.1f}%")

        except Exception as e:
            print(f"❌ ONNX inference test failed: {e}")
            return False

    print("\n" + "=" * 80)
    print("✓ ONNX Export Complete!")
    print("=" * 80)
    print(f"\n📁 ONNX model saved to: {output_path}")
    print(f"📊 Model size: {file_size_mb:.2f} MB")
    print(f"⚡ Expected inference improvement: ~{improvement:.0f}%")

    return True


def main():
    parser = argparse.ArgumentParser(description="Export VITS model to ONNX format")
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to trained model checkpoint (.pth file)"
    )
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to model config file (config.json)"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="model.onnx",
        help="Path to save ONNX model (default: model.onnx)"
    )
    parser.add_argument(
        "--opset_version",
        type=int,
        default=13,
        help="ONNX opset version (default: 13)"
    )
    parser.add_argument(
        "--no_optimize",
        action="store_true",
        help="Disable ONNX optimization"
    )
    parser.add_argument(
        "--no_test",
        action="store_true",
        help="Skip inference testing"
    )

    args = parser.parse_args()

    # Validate inputs
    if not os.path.exists(args.checkpoint_path):
        print(f"❌ Checkpoint not found: {args.checkpoint_path}")
        return

    if not os.path.exists(args.config_path):
        print(f"❌ Config not found: {args.config_path}")
        return

    # Create output directory if needed
    os.makedirs(os.path.dirname(args.output_path) or '.', exist_ok=True)

    # Export
    success = export_to_onnx(
        checkpoint_path=args.checkpoint_path,
        config_path=args.config_path,
        output_path=args.output_path,
        opset_version=args.opset_version,
        optimize=not args.no_optimize,
        test_inference=not args.no_test
    )

    if success:
        print("\n✨ Ready for deployment with ONNX Runtime!")
        print("\nNext steps:")
        print("  1. Test with: python inference_streaming.py --onnx_model model.onnx")
        print("  2. Quantize with: python quantize_model.py --input_model model.onnx")
    else:
        print("\n❌ Export failed. Please check the error messages above.")


if __name__ == "__main__":
    main()