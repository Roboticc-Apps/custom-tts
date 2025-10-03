"""
Streaming TTS Inference with Optimized VITS
============================================

This script provides streaming text-to-speech inference with:
- Sentence-based chunking for low first-chunk latency
- Async audio streaming for real-time playback
- Support for PyTorch, ONNX, and quantized models
- CPU-optimized inference
- Audio buffering and overlap for smooth playback

Usage:
    # With PyTorch model
    python inference_streaming.py \\
        --model_path path/to/best_model.pth \\
        --config_path path/to/config.json \\
        --text "Your text here"

    # With ONNX model (faster)
    python inference_streaming.py \\
        --onnx_model path/to/model.onnx \\
        --text "Your text here"

    # Interactive mode
    python inference_streaming.py --onnx_model model.onnx --interactive
"""

import argparse
import os
import re
import time
import asyncio
from queue import Queue
from threading import Thread
from typing import List, Iterator

import numpy as np
import torch
import sounddevice as sd

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("⚠ ONNX Runtime not available. Install with: pip install onnxruntime")

from TTS.config import load_config
from TTS.tts.models import setup_model
from TTS.utils.io import load_checkpoint
from TTS.tts.utils.text.tokenizer import TTSTokenizer


class StreamingTTSEngine:
    """
    Streaming TTS engine that processes text in chunks and streams audio.
    """

    def __init__(
        self,
        model_path=None,
        config_path=None,
        onnx_model_path=None,
        sample_rate=22050,
        hop_length=256
    ):
        """
        Initialize streaming TTS engine.

        Args:
            model_path: Path to PyTorch model checkpoint
            config_path: Path to model config
            onnx_model_path: Path to ONNX model (if using ONNX)
            sample_rate: Audio sample rate
            hop_length: Hop length for mel-spectrogram
        """
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.model = None
        self.onnx_session = None
        self.tokenizer = None
        self.use_onnx = onnx_model_path is not None

        if self.use_onnx:
            if not ONNX_AVAILABLE:
                raise RuntimeError("ONNX Runtime not installed!")
            self._init_onnx_model(onnx_model_path)
        else:
            if model_path is None or config_path is None:
                raise ValueError("Must provide model_path and config_path for PyTorch mode")
            self._init_pytorch_model(model_path, config_path)

    def _init_pytorch_model(self, model_path, config_path):
        """Initialize PyTorch model."""
        print("🔧 Initializing PyTorch model...")

        # Load config
        self.config = load_config(config_path)

        # Initialize tokenizer
        self.tokenizer = TTSTokenizer.init_from_config(self.config)[0]

        # Initialize model
        self.model = setup_model(self.config)
        load_checkpoint(self.model, model_path)
        self.model.eval()

        if torch.cuda.is_available():
            print("⚠ GPU available but using CPU for consistency")

        print("✓ PyTorch model ready")

    def _init_onnx_model(self, onnx_model_path):
        """Initialize ONNX model."""
        print("🔧 Initializing ONNX model...")

        # Create session options
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = os.cpu_count()

        # Create session
        self.onnx_session = ort.InferenceSession(
            onnx_model_path,
            sess_options=sess_options,
            providers=['CPUExecutionProvider']
        )

        print(f"✓ ONNX model ready (threads: {sess_options.intra_op_num_threads})")

    def split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences for chunk-based streaming.

        Args:
            text: Input text

        Returns:
            List of sentences
        """
        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)

        # Filter out empty sentences
        sentences = [s.strip() for s in sentences if s.strip()]

        return sentences

    def text_to_sequence(self, text: str) -> tuple:
        """
        Convert text to input sequence.

        Args:
            text: Input text

        Returns:
            Tuple of (text_ids, text_length)
        """
        if self.tokenizer:
            # Use tokenizer if available
            text_ids = self.tokenizer.text_to_ids(text)
        else:
            # Simple fallback: character to ID
            char_to_id = {chr(i): i for i in range(32, 127)}
            text_ids = [char_to_id.get(c, 0) for c in text]

        text_ids = np.array([text_ids], dtype=np.int64)
        text_lengths = np.array([len(text_ids[0])], dtype=np.int64)

        return text_ids, text_lengths

    def synthesize_chunk_pytorch(self, text: str) -> np.ndarray:
        """
        Synthesize audio for a text chunk using PyTorch model.

        Args:
            text: Text chunk

        Returns:
            Audio waveform (numpy array)
        """
        with torch.no_grad():
            # Convert text to sequence
            text_ids, text_lengths = self.text_to_sequence(text)
            text_ids = torch.from_numpy(text_ids)
            text_lengths = torch.from_numpy(text_lengths)

            # Prepare aux input
            aux_input = {
                "x_lengths": text_lengths,
                "d_vectors": None,
                "speaker_ids": None,
                "language_ids": None,
                "durations": None
            }

            # Synthesize
            outputs = self.model.inference(text_ids, aux_input)
            audio = outputs["model_outputs"].squeeze().cpu().numpy()

        return audio

    def synthesize_chunk_onnx(self, text: str) -> np.ndarray:
        """
        Synthesize audio for a text chunk using ONNX model.

        Args:
            text: Text chunk

        Returns:
            Audio waveform (numpy array)
        """
        # Convert text to sequence
        text_ids, text_lengths = self.text_to_sequence(text)

        # Prepare inputs
        ort_inputs = {
            'text': text_ids,
            'text_lengths': text_lengths
        }

        # Run inference
        ort_outputs = self.onnx_session.run(None, ort_inputs)
        audio = ort_outputs[0].squeeze()

        return audio

    def synthesize_chunk(self, text: str) -> np.ndarray:
        """
        Synthesize audio for a text chunk.

        Args:
            text: Text chunk

        Returns:
            Audio waveform (numpy array)
        """
        if self.use_onnx:
            return self.synthesize_chunk_onnx(text)
        else:
            return self.synthesize_chunk_pytorch(text)

    def stream_synthesis(self, text: str, overlap_ms: int = 50) -> Iterator[np.ndarray]:
        """
        Stream audio synthesis with chunking.

        Args:
            text: Input text
            overlap_ms: Overlap between chunks in milliseconds

        Yields:
            Audio chunks
        """
        # Split into sentences
        sentences = self.split_into_sentences(text)

        print(f"\n📝 Processing {len(sentences)} sentences...")

        overlap_samples = int(self.sample_rate * overlap_ms / 1000)

        previous_audio = None

        for i, sentence in enumerate(sentences):
            print(f"  [{i+1}/{len(sentences)}] Synthesizing: {sentence[:50]}...")

            start_time = time.time()

            # Synthesize chunk
            audio_chunk = self.synthesize_chunk(sentence)

            synthesis_time = time.time() - start_time
            audio_duration = len(audio_chunk) / self.sample_rate
            rtf = synthesis_time / audio_duration

            print(f"      ⏱ Synthesis: {synthesis_time*1000:.0f}ms | RTF: {rtf:.4f}")

            # Apply crossfade overlap if there's a previous chunk
            if previous_audio is not None and overlap_samples > 0:
                # Crossfade overlap
                fade_out = np.linspace(1, 0, overlap_samples)
                fade_in = np.linspace(0, 1, overlap_samples)

                previous_audio[-overlap_samples:] *= fade_out
                audio_chunk[:overlap_samples] *= fade_in
                audio_chunk[:overlap_samples] += previous_audio[-overlap_samples:]

                # Yield previous chunk (without overlap)
                yield previous_audio[:-overlap_samples]

            previous_audio = audio_chunk

        # Yield final chunk
        if previous_audio is not None:
            yield previous_audio


class AudioStreamer:
    """
    Audio streamer that plays audio chunks in real-time.
    """

    def __init__(self, sample_rate=22050, buffer_size=2048):
        """
        Initialize audio streamer.

        Args:
            sample_rate: Audio sample rate
            buffer_size: Audio buffer size
        """
        self.sample_rate = sample_rate
        self.buffer_size = buffer_size
        self.audio_queue = Queue()
        self.is_playing = False

    def play_stream(self):
        """Play audio from the queue."""
        def audio_callback(outdata, frames, time_info, status):
            if status:
                print(f"⚠ Audio status: {status}")

            # Get audio from queue
            if not self.audio_queue.empty():
                audio_chunk = self.audio_queue.get()

                # Ensure correct shape
                if len(audio_chunk) < frames:
                    audio_chunk = np.pad(audio_chunk, (0, frames - len(audio_chunk)))
                else:
                    audio_chunk = audio_chunk[:frames]

                outdata[:, 0] = audio_chunk
            else:
                # Silence if no audio available
                outdata.fill(0)

        # Start audio stream
        with sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            callback=audio_callback,
            blocksize=self.buffer_size
        ):
            while self.is_playing:
                time.sleep(0.01)

    def add_audio(self, audio_chunk: np.ndarray):
        """Add audio chunk to the queue."""
        self.audio_queue.put(audio_chunk)

    def start(self):
        """Start audio playback."""
        self.is_playing = True
        self.play_thread = Thread(target=self.play_stream, daemon=True)
        self.play_thread.start()

    def stop(self):
        """Stop audio playback."""
        self.is_playing = False
        if hasattr(self, 'play_thread'):
            self.play_thread.join(timeout=1.0)


def main():
    parser = argparse.ArgumentParser(description="Streaming TTS inference")
    parser.add_argument(
        "--model_path",
        type=str,
        help="Path to PyTorch model checkpoint"
    )
    parser.add_argument(
        "--config_path",
        type=str,
        help="Path to model config"
    )
    parser.add_argument(
        "--onnx_model",
        type=str,
        help="Path to ONNX model"
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Text to synthesize"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="output.wav",
        help="Path to save output audio"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive mode"
    )
    parser.add_argument(
        "--no_play",
        action="store_true",
        help="Don't play audio (only save to file)"
    )

    args = parser.parse_args()

    # Validate arguments
    if args.onnx_model is None and (args.model_path is None or args.config_path is None):
        print("❌ Must provide either --onnx_model or both --model_path and --config_path")
        return

    # Initialize engine
    print("=" * 80)
    print("🎙️  Streaming TTS Engine")
    print("=" * 80)

    engine = StreamingTTSEngine(
        model_path=args.model_path,
        config_path=args.config_path,
        onnx_model_path=args.onnx_model
    )

    print("✓ Engine initialized\n")

    # Interactive mode
    if args.interactive:
        print("🎯 Interactive mode - Type text to synthesize (Ctrl+C to exit)\n")

        try:
            while True:
                text = input("💬 Enter text: ")
                if not text.strip():
                    continue

                print()
                start_time = time.time()

                # Synthesize and collect audio
                audio_chunks = []
                for chunk in engine.stream_synthesis(text):
                    audio_chunks.append(chunk)

                total_time = time.time() - start_time

                # Concatenate audio
                full_audio = np.concatenate(audio_chunks)

                # Play audio
                if not args.no_play:
                    print(f"\n🔊 Playing audio ({len(full_audio)/engine.sample_rate:.2f}s)...")
                    sd.play(full_audio, engine.sample_rate)
                    sd.wait()

                print(f"\n✓ Total time: {total_time:.2f}s")
                print(f"✓ Audio length: {len(full_audio)/engine.sample_rate:.2f}s")
                print(f"✓ RTF: {total_time / (len(full_audio)/engine.sample_rate):.4f}\n")

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")

    # Single text mode
    elif args.text:
        print(f"💬 Input text: {args.text}\n")

        start_time = time.time()

        # Synthesize and collect audio
        audio_chunks = []
        for chunk in engine.stream_synthesis(args.text):
            audio_chunks.append(chunk)

        total_time = time.time() - start_time

        # Concatenate audio
        full_audio = np.concatenate(audio_chunks)

        # Save audio
        from scipy.io.wavfile import write as write_wav
        write_wav(args.output_path, engine.sample_rate, (full_audio * 32767).astype(np.int16))
        print(f"\n💾 Audio saved to: {args.output_path}")

        # Play audio
        if not args.no_play:
            print(f"🔊 Playing audio...")
            sd.play(full_audio, engine.sample_rate)
            sd.wait()

        # Print stats
        print("\n" + "=" * 80)
        print("📊 SYNTHESIS STATISTICS")
        print("=" * 80)
        print(f"Total time:     {total_time:.2f}s")
        print(f"Audio length:   {len(full_audio)/engine.sample_rate:.2f}s")
        print(f"Real-time factor: {total_time / (len(full_audio)/engine.sample_rate):.4f}")
        print(f"Sample rate:    {engine.sample_rate} Hz")
        print(f"Audio samples:  {len(full_audio):,}")
        print("=" * 80)

    else:
        print("❌ Must provide --text or use --interactive mode")


if __name__ == "__main__":
    main()