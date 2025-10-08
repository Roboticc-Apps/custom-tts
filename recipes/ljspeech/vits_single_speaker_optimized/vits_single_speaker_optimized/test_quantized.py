"""
Test quantized ONNX model with actual text-to-speech
"""
import onnxruntime as ort
import soundfile as sf
import time
import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

print("="*70)
print("Quantized Model Inference Test")
print("="*70)

# Load config
config_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/config.json"
quantized_model_path = "vits_model_quint8.onnx"

print("\nLoading configuration...")
config = VitsConfig()
config.load_json(config_path)

# Initialize tokenizer
print("Initializing tokenizer...")
ap = AudioProcessor.init_from_config(config)
tokenizer, config = TTSTokenizer.init_from_config(config)

# Create ONNX session
print("Loading quantized ONNX model...")
sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess_options.intra_op_num_threads = os.cpu_count()

session = ort.InferenceSession(
    quantized_model_path,
    sess_options=sess_options,
    providers=['CPUExecutionProvider']
)

file_size_mb = os.path.getsize(quantized_model_path) / (1024 * 1024)

print(f"[OK] Quantized model loaded")
print(f"[OK] Model size: {file_size_mb:.2f} MB")
print(f"[OK] Providers: {session.get_providers()}")

# Test sentence
test_text = "ONNX runtime provides optimized CPU execution."

print("\n" + "="*70)
print("Generating audio...")
print("="*70)

print(f"\nText: {test_text}")

try:
    # Tokenize
    inputs = tokenizer.text_to_ids(test_text)
    x = np.array([inputs], dtype=np.int64)

    # Prepare ONNX inputs
    ort_inputs = {'text': x}

    # Run inference
    start = time.time()
    ort_outputs = session.run(None, ort_inputs)
    elapsed = time.time() - start

    wav = ort_outputs[0]

    # Ensure correct shape
    if wav.ndim > 2:
        wav = wav.squeeze()

    # Save audio
    output_file = "quantized_test.wav"
    sf.write(output_file, wav, 22050)

    duration = len(wav) / 22050
    rtf = elapsed / duration

    print(f"\n[OK] Audio duration: {duration:.2f}s")
    print(f"[OK] Generation time: {elapsed:.2f}s")
    print(f"[OK] Real-time factor: {rtf:.2f}x")
    print(f"[OK] Saved to: {output_file}")

    if rtf < 1.0:
        print(f"[OK] Faster than real-time!")
    else:
        print(f"[WARNING] Slower than real-time")

except Exception as e:
    print(f"[ERROR] Error generating audio: {e}")
    import traceback
    traceback.print_exc()

print("="*70)
