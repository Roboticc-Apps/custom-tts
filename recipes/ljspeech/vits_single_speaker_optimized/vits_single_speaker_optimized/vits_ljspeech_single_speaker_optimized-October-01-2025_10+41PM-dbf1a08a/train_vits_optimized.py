"""
Optimized VITS Training Script for Single-Speaker, CPU-Friendly TTS
====================================================================

This script trains a smaller, faster VITS model optimized for:
- Single speaker (no multi-speaker complexity)
- Real-time inference on CPU
- Reduced model parameters (60-70% of original)
- Efficient inference with potential for streaming

Usage:
    python recipes/ljspeech/vits_single_speaker_optimized/train_vits_optimized.py

Requirements:
    - LJSpeech dataset downloaded in recipes/ljspeech/LJSpeech-1.1/
    - Run from TTS root directory
"""

import os
import sys
import json

# Fix Windows encoding issues
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

from trainer import Trainer, TrainerArgs

from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.models.vits import Vits, VitsAudioConfig, VitsArgs
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

# Get the output path from this script's location
output_path = os.path.dirname(os.path.abspath(__file__))

# Load the optimized config
config_path = os.path.join(output_path, "config_small.json")
with open(config_path, 'r') as f:
    config_dict = json.load(f)

# Create VitsConfig from the JSON config
config = VitsConfig()

# Update config with values from JSON
config.model = config_dict["model"]
config.run_name = config_dict["run_name"]

# Model args - optimized for CPU inference
config.model_args = VitsArgs(
    num_chars=None,
    out_channels=513,
    spec_segment_size=32,
    hidden_channels=128,  # Reduced from 192
    hidden_channels_ffn_text_encoder=512,  # Reduced from 768
    num_heads_text_encoder=2,
    num_layers_text_encoder=4,  # Reduced from 6
    kernel_size_text_encoder=3,
    dropout_p_text_encoder=0.1,
    dropout_p_duration_predictor=0.5,
    kernel_size_posterior_encoder=5,
    dilation_rate_posterior_encoder=1,
    num_layers_posterior_encoder=12,  # Reduced from 16
    kernel_size_flow=5,
    dilation_rate_flow=1,
    num_layers_flow=3,  # Reduced from 4
    resblock_type_decoder="1",
    resblock_kernel_sizes_decoder=[3, 7, 11],
    resblock_dilation_sizes_decoder=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    upsample_rates_decoder=[8, 8, 2, 2],
    upsample_initial_channel_decoder=256,  # Reduced from 512
    upsample_kernel_sizes_decoder=[16, 16, 4, 4],
    use_sdp=True,
    noise_scale=0.667,
    inference_noise_scale=0.667,
    inference_noise_scale_dp=1.0,
    length_scale=1.0,
    # Single speaker settings
    use_speaker_embedding=False,
    num_speakers=0,
    speaker_embedding_channels=0,
    # No language embedding
    use_language_embedding=False,
    embedded_language_dim=0,
    # No d-vectors
    use_d_vector_file=False,
    d_vector_dim=0,
    d_vector_file=None
)

# Audio config
config.audio = VitsAudioConfig(
    sample_rate=22050,
    win_length=1024,
    hop_length=256,
    num_mels=80,
    mel_fmin=0,
    mel_fmax=None
)

# Training config
config.batch_size = 24
config.eval_batch_size = 8
config.batch_group_size = 0
config.num_loader_workers = 0  # Set to 0 for Windows compatibility
config.num_eval_loader_workers = 0  # Set to 0 for Windows compatibility
config.run_eval = True
config.test_delay_epochs = -1
config.epochs = 800
config.text_cleaner = "english_cleaners"
config.use_phonemes = True
config.phoneme_language = "en-us"
config.phoneme_cache_path = os.path.join(output_path, "phoneme_cache")
config.compute_input_seq_cache = True
config.print_step = 25
config.print_eval = True
config.mixed_precision = True
config.output_path = output_path

# Optimizer config
config.grad_clip = [1000.0, 1000.0]
config.lr_gen = 0.0002
config.lr_disc = 0.0002
config.lr_scheduler_gen = "ExponentialLR"
config.lr_scheduler_gen_params = {"gamma": 0.999875, "last_epoch": -1}
config.lr_scheduler_disc = "ExponentialLR"
config.lr_scheduler_disc_params = {"gamma": 0.999875, "last_epoch": -1}
config.scheduler_after_epoch = True
config.optimizer = "AdamW"
config.optimizer_params = {"betas": [0.8, 0.99], "eps": 1e-9, "weight_decay": 0.01}

# Loss weights
config.kl_loss_alpha = 1.0
config.disc_loss_alpha = 1.0
config.gen_loss_alpha = 1.0
config.feat_loss_alpha = 1.0
config.mel_loss_alpha = 45.0
config.dur_loss_alpha = 1.0

# Data config
config.return_wav = True
config.compute_linear_spec = True
config.use_weighted_sampler = False
config.weighted_sampler_attrs = {}
config.weighted_sampler_multipliers = {}
config.r = 1
config.add_blank = True

# Test sentences
config.test_sentences = [
    ["It took me quite a long time to develop a voice, and now that I have it I'm not going to be silent."],
    ["Be a voice, not an echo."],
    ["I'm sorry Dave. I'm afraid I can't do that."],
    ["This cake is great. It's so delicious and moist."],
    ["Prior to November 22, 1963."],
    ["The quick brown fox jumps over the lazy dog."],
    ["Testing real-time text to speech synthesis on CPU."]
]

# Dataset config
from TTS.tts.configs.shared_configs import BaseDatasetConfig

dataset_config = BaseDatasetConfig(
    formatter="ljspeech",
    dataset_name="ljspeech",
    path=os.path.join(output_path, "../LJSpeech-1.1/"),
    meta_file_train="metadata.csv",
    meta_file_val=None,
    language="en"
)
config.datasets = [dataset_config]

# Checkpoint config
config.save_step = 10000
config.save_n_checkpoints = 5
config.save_checkpoints = True
config.save_all_best = False
config.save_best_after = 50000

# Audio length limits
config.max_audio_len = 220500  # ~10 seconds at 22050 Hz
config.min_audio_len = 0
config.min_seq_len = 0
config.max_seq_len = 500

# Additional config
config.cudnn_benchmark = False

if __name__ == "__main__":
    print("=" * 80)
    print("VITS Single-Speaker Optimized Training")
    print("=" * 80)
    print(f"Model Configuration:")
    print(f"  - Hidden Channels: {config.model_args.hidden_channels}")
    print(f"  - Text Encoder Layers: {config.model_args.num_layers_text_encoder}")
    print(f"  - Posterior Encoder Layers: {config.model_args.num_layers_posterior_encoder}")
    print(f"  - Flow Layers: {config.model_args.num_layers_flow}")
    print(f"  - Single Speaker: {config.model_args.num_speakers == 0}")
    print(f"\nTraining Configuration:")
    print(f"  - Batch Size: {config.batch_size}")
    print(f"  - Epochs: {config.epochs}")
    print(f"  - Mixed Precision: {config.mixed_precision}")
    print(f"  - Use Phonemes: {config.use_phonemes}")
    print(f"  - DataLoader Workers: {config.num_loader_workers} (Windows compatible)")
    print(f"\nOutput Path: {output_path}")
    print("=" * 80)

    # INITIALIZE THE AUDIO PROCESSOR
    ap = AudioProcessor.init_from_config(config)

    # INITIALIZE THE TOKENIZER
    tokenizer, config = TTSTokenizer.init_from_config(config)

    print(f"\n✓ Tokenizer initialized with {tokenizer.characters.num_chars} characters")

    # LOAD DATA SAMPLES
    print(f"\n📊 Loading dataset...")
    train_samples, eval_samples = load_tts_samples(
        dataset_config,
        eval_split=True,
        eval_split_max_size=config.eval_split_max_size,
        eval_split_size=config.eval_split_size,
    )

    print(f"✓ Training samples: {len(train_samples)}")
    print(f"✓ Evaluation samples: {len(eval_samples)}")

    # INITIALIZE THE MODEL
    print(f"\n🔧 Initializing model...")
    model = Vits(config, ap, tokenizer, speaker_manager=None)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Total parameters: {total_params:,}")
    print(f"✓ Trainable parameters: {trainable_params:,}")
    print(f"✓ Estimated model size: ~{total_params * 4 / 1024 / 1024:.1f} MB (FP32)")

    # INITIALIZE THE TRAINER
    print(f"\n🎯 Starting training...")
    trainer = Trainer(
        TrainerArgs(),
        config,
        output_path,
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )

    # START TRAINING
    trainer.fit()

    print("\n" + "=" * 80)
    print("✓ Training completed!")
    print(f"✓ Model checkpoints saved in: {output_path}")
    print("=" * 80)
