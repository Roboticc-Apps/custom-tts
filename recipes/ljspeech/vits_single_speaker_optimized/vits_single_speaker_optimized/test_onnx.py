"""
Test ONNX model inference
"""
import torch
import onnxruntime as ort
import soundfile as sf
import time
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

print("="*70)
print("ONNX Model Inference Test")
print("="*70)

# Load config
config_path = "vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/config.json"
onnx_model_path = "vits_model.onnx"

print("\nLoading configuration...")
config = VitsConfig()
config.load_json(config_path)

# Initialize tokenizer
print("Initializing tokenizer...")
ap = AudioProcessor.init_from_config(config)
tokenizer, config = TTSTokenizer.init_from_config(config)

# Create ONNX session
print("Loading ONNX model...")
sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess_options.intra_op_num_threads = os.cpu_count()

session = ort.InferenceSession(
    onnx_model_path,
    sess_options=sess_options,
    providers=['CPUExecutionProvider']
)

print(f"[OK] ONNX model loaded")
print(f"[OK] Providers: {session.get_providers()}")

# Test sentences
test_texts = [
    "This model has been exported to ONNX format for faster inference.",
    "ONNX runtime provides optimized CPU execution.",
]

print("\n" + "="*70)
print("Generating audio samples...")
print("="*70)

total_time = 0
generated_files = []

for i, text in enumerate(test_texts, 1):
    print(f"\n[{i}/{len(test_texts)}] Text: {text}")

    try:
        # Tokenize
        inputs = tokenizer.text_to_ids(text)
        x = torch.LongTensor(inputs).unsqueeze(0)

        # Prepare ONNX inputs
        ort_inputs = {'text': x.numpy()}

        # Run inference
        start = time.time()
        ort_outputs = session.run(None, ort_inputs)
        elapsed = time.time() - start
        total_time += elapsed

        wav = ort_outputs[0]

        # Ensure correct shape
        if wav.ndim > 2:
            wav = wav.squeeze()

        # Save audio
        output_file = f"onnx_output_{i}.wav"
        sf.write(output_file, wav, 22050)
        generated_files.append(output_file)

        duration = len(wav) / 22050
        rtf = elapsed / duration

        print(f"  [OK] Audio duration: {duration:.2f}s")
        print(f"  [OK] Generation time: {elapsed:.2f}s")
        print(f"  [OK] Real-time factor: {rtf:.2f}x")
        print(f"  [OK] Saved to: {output_file}")

    except Exception as e:
        print(f"  [ERROR] Error generating audio: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "="*70)
print("Summary")
print("="*70)
print(f"Successful samples: {len(generated_files)}/{len(test_texts)}")
print(f"Total generation time: {total_time:.2f}s")
if generated_files:
    print(f"Average time per sample: {total_time/len(generated_files):.2f}s")
print("\nGenerated files:")
for f in generated_files:
    print(f"  - {f}")
print("="*70)
