"""
Simple ONNX Export Script for VITS Model (Windows-compatible)
"""
import argparse
import os
import time
import sys

import numpy as np
import torch
import onnx
import onnxruntime as ort

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.models.vits import Vits
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor


def export_to_onnx(checkpoint_path, config_path, output_path):
    print("="*80)
    print("Exporting VITS Model to ONNX")
    print("="*80)

    # Load config
    print(f"\nLoading config from: {config_path}")
    config = VitsConfig()
    config.load_json(config_path)

    # Initialize components
    print("Initializing model components...")
    ap = AudioProcessor.init_from_config(config)
    tokenizer, config = TTSTokenizer.init_from_config(config)

    # Initialize model
    print("Loading model...")
    model = Vits(config, ap, tokenizer, speaker_manager=None)

    # Load checkpoint
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    model.eval()

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[OK] Model parameters: {total_params:,}")
    print(f"[OK] Training step: {checkpoint['step']}, epoch: {checkpoint['epoch']}")

    # Prepare dummy inputs
    print("\nPreparing dummy inputs for export...")
    dummy_text = torch.randint(0, 100, (1, 50), dtype=torch.long)

    print(f"[OK] Input text shape: {dummy_text.shape}")

    # Test PyTorch inference
    print("\nTesting PyTorch inference...")
    with torch.no_grad():
        # Warmup
        for _ in range(3):
            _ = model.inference(dummy_text)

        # Benchmark
        start_time = time.time()
        num_runs = 10
        for _ in range(num_runs):
            pytorch_output = model.inference(dummy_text)
        pytorch_time = (time.time() - start_time) / num_runs

    print(f"[OK] PyTorch inference time: {pytorch_time*1000:.2f} ms")
    print(f"[OK] Output waveform shape: {pytorch_output['model_outputs'].shape}")

    # Export to ONNX
    print(f"\nExporting to ONNX format...")
    print(f"Output path: {output_path}")

    try:
        # Create wrapper for ONNX export
        class VitsONNXWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, text):
                outputs = self.model.inference(text)
                return outputs["model_outputs"]

        wrapped_model = VitsONNXWrapper(model)
        wrapped_model.eval()

        # Export with torch.onnx
        torch.onnx.export(
            wrapped_model,
            dummy_text,
            output_path,
            input_names=['text'],
            output_names=['waveform'],
            dynamic_axes={
                'text': {0: 'batch_size', 1: 'sequence_length'},
                'waveform': {0: 'batch_size', 2: 'audio_length'}
            },
            opset_version=13,
            do_constant_folding=True,
            verbose=False,
            export_params=True
        )

        print("[OK] ONNX export successful!")

    except Exception as e:
        print(f"[ERROR] ONNX export failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Validate ONNX model
    print("\nValidating ONNX model...")
    try:
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("[OK] ONNX model is valid")

        # Get file size
        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"[OK] File size: {file_size_mb:.2f} MB")

    except Exception as e:
        print(f"[ERROR] ONNX validation failed: {e}")
        return False

    # Test ONNX inference
    print("\nTesting ONNX inference...")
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

        print("[OK] ONNX Runtime session created")
        print(f"[OK] Execution providers: {session.get_providers()}")

        # Prepare inputs
        ort_inputs = {'text': dummy_text.numpy()}

        # Warmup
        for _ in range(3):
            _ = session.run(None, ort_inputs)

        # Benchmark
        start_time = time.time()
        for _ in range(num_runs):
            ort_outputs = session.run(None, ort_inputs)
        onnx_time = (time.time() - start_time) / num_runs

        print(f"[OK] ONNX inference time: {onnx_time*1000:.2f} ms")
        print(f"[OK] Output waveform shape: {ort_outputs[0].shape}")

        # Compare outputs
        pytorch_audio = pytorch_output['model_outputs'].cpu().numpy()
        onnx_audio = ort_outputs[0]

        max_diff = np.abs(pytorch_audio - onnx_audio).max()
        mean_diff = np.abs(pytorch_audio - onnx_audio).mean()

        print(f"\nOutput comparison:")
        print(f"  - Max difference: {max_diff:.6f}")
        print(f"  - Mean difference: {mean_diff:.6f}")

        if max_diff < 0.01:
            print("  [OK] Outputs match within tolerance")
        else:
            print("  [WARNING] Large difference detected")

        # Performance comparison
        speedup = pytorch_time / onnx_time
        improvement = ((pytorch_time - onnx_time) / pytorch_time) * 100

        print(f"\nPerformance comparison:")
        print(f"  - PyTorch: {pytorch_time*1000:.2f} ms")
        print(f"  - ONNX: {onnx_time*1000:.2f} ms")
        print(f"  - Speedup: {speedup:.2f}x")
        print(f"  - Improvement: {improvement:+.1f}%")

    except Exception as e:
        print(f"[ERROR] ONNX inference test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n" + "="*80)
    print("ONNX Export Complete!")
    print("="*80)
    print(f"\nONNX model saved to: {output_path}")
    print(f"Model size: {file_size_mb:.2f} MB")
    print(f"Performance improvement: ~{improvement:.0f}%")

    return True


def main():
    parser = argparse.ArgumentParser(description="Export VITS model to ONNX")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--config_path", type=str, required=True, help="Path to config")
    parser.add_argument("--output_path", type=str, default="vits_model.onnx", help="Output path")

    args = parser.parse_args()

    if not os.path.exists(args.checkpoint_path):
        print(f"[ERROR] Checkpoint not found: {args.checkpoint_path}")
        return

    if not os.path.exists(args.config_path):
        print(f"[ERROR] Config not found: {args.config_path}")
        return

    success = export_to_onnx(args.checkpoint_path, args.config_path, args.output_path)

    if success:
        print("\n[SUCCESS] Ready for deployment with ONNX Runtime!")
    else:
        print("\n[FAILED] Export failed. Check error messages above.")


if __name__ == "__main__":
    main()
