"""
Test checkpoint quality by generating audio samples.
"""
import sys
import os
import torch
from TTS.utils.manage import ModelManager
from TTS.utils.synthesizer import Synthesizer
from TTS.config import load_config
from TTS.tts.models import setup_model

# Test sentences
TEST_SENTENCES = [
    "Hello, this is a test of the trained voice model.",
    "The quick brown fox jumps over the lazy dog.",
    "I'm testing the quality of this checkpoint after two days of training.",
    "How does this voice sound to you?",
]

def test_checkpoint(checkpoint_path, config_path, output_dir="test_outputs"):
    """Test checkpoint by generating audio samples."""

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Testing checkpoint: {checkpoint_path}")
    print(f"{'='*60}\n")

    # Load config
    config = load_config(config_path)

    # Setup model
    model = setup_model(config)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    model.eval()

    # Move to CPU (since you want CPU inference)
    device = torch.device('cpu')
    model = model.to(device)

    print(f"Model loaded successfully!")
    print(f"Step: {checkpoint.get('step', 'unknown')}")
    print(f"Epoch: {checkpoint.get('epoch', 'unknown')}")
    if 'best_loss' in checkpoint:
        print(f"Best loss: {checkpoint['best_loss']:.4f}")
    print()

    # Generate audio for each test sentence
    for i, text in enumerate(TEST_SENTENCES):
        print(f"Generating: '{text}'")

        try:
            # Preprocess text to tokens
            text_inputs = model.tokenizer.text_to_ids(text)
            text_inputs = torch.LongTensor(text_inputs).unsqueeze(0).to(device)

            # Synthesize
            with torch.no_grad():
                outputs = model.inference(text_inputs)

            # Get audio - try different keys
            if isinstance(outputs, dict):
                if 'model_outputs' in outputs:
                    audio = outputs['model_outputs']
                elif 'waveform' in outputs:
                    audio = outputs['waveform']
                else:
                    # Just get the first tensor value
                    audio = list(outputs.values())[0]
            else:
                audio = outputs

            # Convert to numpy if tensor
            if isinstance(audio, torch.Tensor):
                audio = audio.squeeze().cpu().numpy()

            # Save audio
            output_path = os.path.join(output_dir, f"sample_{i+1}.wav")

            import soundfile as sf
            sf.write(output_path, audio, config.audio.sample_rate)

            print(f"  >> Saved to: {output_path}\n")

        except Exception as e:
            print(f"  >> Error: {e}\n")

    print(f"{'='*60}")
    print(f"Audio samples saved to: {os.path.abspath(output_dir)}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    # Path to best checkpoint
    checkpoint_dir = "vits_ljspeech_single_speaker_optimized-October-01-2025_10+41PM-dbf1a08a"
    checkpoint_path = os.path.join(checkpoint_dir, "best_model.pth")
    config_path = os.path.join(checkpoint_dir, "config.json")

    # Check if files exist
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        sys.exit(1)

    if not os.path.exists(config_path):
        print(f"Error: Config not found at {config_path}")
        sys.exit(1)

    # Test the checkpoint
    test_checkpoint(checkpoint_path, config_path, output_dir=os.path.join(checkpoint_dir, "test_outputs"))
