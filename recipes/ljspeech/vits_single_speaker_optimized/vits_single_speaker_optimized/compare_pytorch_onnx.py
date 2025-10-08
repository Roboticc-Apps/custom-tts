"""
Compare PyTorch vs ONNX inference performance
"""
import torch
import onnxruntime as ort
import soundfile as sf
import time
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.models.vits import Vits
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

print("="*80)
print("PyTorch vs ONNX Performance Comparison")
print("="*80)

# Paths
config_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/config.json"
checkpoint_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/best_model.pth"
onnx_model_path = "vits_model.onnx"

# Load config
print("\nLoading configuration...")
config = VitsConfig()
config.load_json(config_path)
ap = AudioProcessor.init_from_config(config)
tokenizer, config = TTSTokenizer.init_from_config(config)

# Load PyTorch model
print("Loading PyTorch model...")
pytorch_model = Vits(config, ap, tokenizer, speaker_manager=None)
checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
pytorch_model.load_state_dict(checkpoint['model'])
pytorch_model.eval()
print("[OK] PyTorch model loaded")

# Load ONNX model
print("Loading ONNX model...")
sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess_options.intra_op_num_threads = os.cpu_count()
onnx_session = ort.InferenceSession(
    onnx_model_path,
    sess_options=sess_options,
    providers=['CPUExecutionProvider']
)
print("[OK] ONNX model loaded")

# Test with same text (using text that doesn't trigger phoneme errors)
test_text = "ONNX runtime provides optimized CPU execution."

print(f"\nTest text: {test_text}")
print("\n" + "="*80)

# Prepare input
inputs = tokenizer.text_to_ids(test_text)
x = torch.LongTensor(inputs).unsqueeze(0)

# Test PyTorch
print("\nTesting PyTorch inference...")
with torch.no_grad():
    # Warmup
    for _ in range(3):
        _ = pytorch_model.inference(x)

    # Benchmark
    start = time.time()
    num_runs = 5
    for _ in range(num_runs):
        pytorch_output = pytorch_model.inference(x)
    pytorch_time = (time.time() - start) / num_runs

wav_pytorch = pytorch_output['model_outputs'].cpu().numpy()
if wav_pytorch.ndim > 1:
    wav_pytorch = wav_pytorch.squeeze()

duration_pytorch = len(wav_pytorch) / 22050
rtf_pytorch = pytorch_time / duration_pytorch

print(f"  Audio duration: {duration_pytorch:.2f}s")
print(f"  Generation time: {pytorch_time:.2f}s")
print(f"  Real-time factor: {rtf_pytorch:.2f}x")

sf.write("comparison_pytorch.wav", wav_pytorch, 22050)
print(f"  Saved to: comparison_pytorch.wav")

# Test ONNX
print("\nTesting ONNX inference...")
ort_inputs = {'text': x.numpy()}

# Warmup
for _ in range(3):
    _ = onnx_session.run(None, ort_inputs)

# Benchmark
start = time.time()
for _ in range(num_runs):
    onnx_outputs = onnx_session.run(None, ort_inputs)
onnx_time = (time.time() - start) / num_runs

wav_onnx = onnx_outputs[0]
if wav_onnx.ndim > 1:
    wav_onnx = wav_onnx.squeeze()

duration_onnx = len(wav_onnx) / 22050
rtf_onnx = onnx_time / duration_onnx

print(f"  Audio duration: {duration_onnx:.2f}s")
print(f"  Generation time: {onnx_time:.2f}s")
print(f"  Real-time factor: {rtf_onnx:.2f}x")

sf.write("comparison_onnx.wav", wav_onnx, 22050)
print(f"  Saved to: comparison_onnx.wav")

# Comparison
print("\n" + "="*80)
print("Performance Comparison")
print("="*80)

print(f"\nPyTorch:")
print(f"  - Generation time: {pytorch_time*1000:.2f} ms")
print(f"  - RTF: {rtf_pytorch:.2f}x")
print(f"  - Audio length: {duration_pytorch:.2f}s")

print(f"\nONNX:")
print(f"  - Generation time: {onnx_time*1000:.2f} ms")
print(f"  - RTF: {rtf_onnx:.2f}x")
print(f"  - Audio length: {duration_onnx:.2f}s")

speedup = pytorch_time / onnx_time
improvement = ((pytorch_time - onnx_time) / pytorch_time) * 100

print(f"\nComparison:")
if speedup > 1.0:
    print(f"  - ONNX is {speedup:.2f}x FASTER than PyTorch")
    print(f"  - Speed improvement: {improvement:.1f}%")
else:
    print(f"  - PyTorch is {1/speedup:.2f}x FASTER than ONNX")
    print(f"  - ONNX is slower by: {-improvement:.1f}%")

# Model sizes
pytorch_size_mb = os.path.getsize(checkpoint_path) / (1024 * 1024)
onnx_size_mb = os.path.getsize(onnx_model_path) / (1024 * 1024)

print(f"\nModel Sizes:")
print(f"  - PyTorch: {pytorch_size_mb:.2f} MB")
print(f"  - ONNX: {onnx_size_mb:.2f} MB")
print(f"  - Size reduction: {((pytorch_size_mb - onnx_size_mb) / pytorch_size_mb * 100):.1f}%")

print("\n" + "="*80)
