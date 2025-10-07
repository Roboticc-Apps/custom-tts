# Single-Speaker TTS Dataset Options

## Recommended Datasets for Single-Speaker TTS Training

### 🏆 **Best Choice: LJSpeech** (Already Configured)

**Details:**
- **Speaker**: Linda Johnson (female, US English)
- **Duration**: ~24 hours
- **Clips**: 13,100 audio files
- **Sample Rate**: 22,050 Hz
- **Quality**: Studio quality, very clean
- **Format**: WAV files + metadata.csv
- **Size**: ~2.6 GB
- **License**: Public domain

**Download:**
```bash
cd recipes/ljspeech
bash download_ljspeech.sh
```

**Why LJSpeech?**
- ✅ Industry standard benchmark
- ✅ High audio quality
- ✅ Already configured in our training script
- ✅ Widely used, proven results
- ✅ Free and public domain

---

## Alternative Single-Speaker Datasets

### 1. **Nancy Corpus** (English, Female)

**Details:**
- **Speaker**: Nancy (female, US English)
- **Duration**: ~3-4 hours
- **Sample Rate**: 16,000 Hz
- **Quality**: Studio quality
- **Download**: Available on OpenSLR
- **Use Case**: Smaller, faster training

**Setup:**
```bash
# Download from OpenSLR
wget https://www.cstr.ed.ac.uk/downloads/nancy_corpus/nancy_corpus.tar.bz2
tar -xjf nancy_corpus.tar.bz2
```

### 2. **Thorsten Dataset** (German, Male)

**Details:**
- **Speaker**: Thorsten Müller (male, German)
- **Duration**: ~23 hours
- **Clips**: 22,816 audio files
- **Sample Rate**: 22,050 Hz
- **Quality**: Very high
- **Download**: https://openslr.org/95/
- **Use Case**: German language TTS

### 3. **Elise Dataset** (English, Female)

**Details:**
- **Speaker**: Elise (female, English)
- **Duration**: ~3 hours
- **Quality**: Good
- **Download**: Hugging Face `Jinsaryko/Elise`
- **Use Case**: Smaller dataset, emotion-capable

**Setup:**
```python
from datasets import load_dataset
dataset = load_dataset("Jinsaryko/Elise")
```

---

## Extract Single Speaker from Multi-Speaker Datasets

### **Hi-Fi TTS** (English, Multi-Speaker → Single)

**Details:**
- **Total Duration**: 292 hours
- **Speakers**: 10 (each 17+ hours)
- **Sample Rate**: 44,100 Hz
- **Quality**: Very high (hi-fi)
- **Download**: https://www.openslr.org/109/

**Individual Speaker Sizes:**
- Speaker 6097: 39.5 hours (largest)
- Speaker 9017: 25.3 hours
- Speaker 92: 21.2 hours
- Others: 17-20 hours each

**Setup:**
```bash
# Download one speaker
wget https://www.openslr.org/resources/109/hifi_tts_v0_6097.tar.gz
tar -xzf hifi_tts_v0_6097.tar.gz
```

### **LibriTTS-R** (English, Multi-Speaker → Single)

**Details:**
- **Total Duration**: 585 hours
- **Speakers**: 2,456
- **Sample Rate**: 24,000 Hz
- **Quality**: High (cleaned and enhanced)
- **Download**: https://www.openslr.org/141/

**Best Single Speakers:**
- Can extract individual speakers with 5-10+ hours each
- Higher sample rate (24kHz) than LJSpeech

---

## Dataset Comparison Table

| Dataset | Speaker | Language | Hours | Sample Rate | Size | Quality | Best For |
|---------|---------|----------|-------|-------------|------|---------|----------|
| **LJSpeech** | Female | English | 24 | 22.05 kHz | 2.6 GB | ⭐⭐⭐⭐⭐ | **Benchmark, General** |
| Nancy | Female | English | 3-4 | 16 kHz | ~500 MB | ⭐⭐⭐⭐ | Quick training |
| Elise | Female | English | 3 | 22.05 kHz | ~400 MB | ⭐⭐⭐ | Emotion-capable |
| Thorsten | Male | German | 23 | 22.05 kHz | 3.5 GB | ⭐⭐⭐⭐⭐ | German TTS |
| Hi-Fi (single) | Mixed | English | 17-40 | 44.1 kHz | 3-6 GB | ⭐⭐⭐⭐⭐ | Hi-Fi quality |
| LibriTTS-R (single) | Mixed | English | 5-10 | 24 kHz | 1-2 GB | ⭐⭐⭐⭐ | High sample rate |

---

## Recommended Choice by Use Case

### 🎯 **For This Optimized VITS Recipe**
**Use LJSpeech** - It's already configured and is the industry standard.

### 🚀 **For Fastest Training** (Learning/Testing)
**Use Nancy or Elise** - Smaller datasets (3-4 hours) train in ~12-18 hours instead of 2-3 days.

### 🎵 **For Best Quality**
**Use Hi-Fi TTS (single speaker)** - 44.1 kHz, studio quality, but requires resampling.

### 🌍 **For Other Languages**
- German: **Thorsten**
- Spanish: M-AILABS Spanish
- French: M-AILABS French

### 💼 **For Production Male Voice**
**Extract from LibriTTS-R** - Find a good male speaker with clean recordings.

---

## How to Use a Different Dataset

### Option 1: LJSpeech-Compatible Format (Easiest)

If your dataset has the same format as LJSpeech:
```
your_dataset/
├── wavs/
│   ├── audio001.wav
│   ├── audio002.wav
│   └── ...
└── metadata.csv  # Format: filename|raw_text|normalized_text
```

**Just change the path in config:**
```json
{
  "datasets": [{
    "formatter": "ljspeech",
    "path": "path/to/your_dataset/",
    "meta_file_train": "metadata.csv"
  }]
}
```

### Option 2: Custom Formatter

Create a custom formatter in `TTS/tts/datasets/formatters.py`:

```python
def my_dataset(root_path, meta_file, **kwargs):
    """Custom dataset formatter"""
    txt_file = os.path.join(root_path, meta_file)
    items = []
    speaker_name = "my_speaker"

    with open(txt_file, "r", encoding="utf-8") as f:
        for line in f:
            # Parse your format
            audio_file, text = line.strip().split("|")
            audio_file = os.path.join(root_path, "wavs", audio_file + ".wav")

            items.append({
                "text": text,
                "audio_file": audio_file,
                "speaker_name": speaker_name,
                "root_path": root_path
            })

    return items
```

Then use `"formatter": "my_dataset"` in config.

---

## Dataset Quality Requirements

For best results, your dataset should have:

✅ **Audio Quality:**
- Sample rate: 22,050 Hz minimum (44,100 Hz for hi-fi)
- Bit depth: 16-bit minimum
- Format: WAV or FLAC
- No background noise
- Consistent volume levels

✅ **Recording Quality:**
- Studio or quiet environment
- Professional or semi-professional microphone
- No clipping or distortion
- Minimal mouth sounds

✅ **Content:**
- Diverse sentences (questions, statements, emotions)
- Natural prosody and intonation
- Clear pronunciation
- Minimum 3 hours (10+ hours recommended)

✅ **Transcriptions:**
- Accurate text transcriptions
- Normalized text (numbers as words, etc.)
- Proper punctuation

---

## Quick Start with LJSpeech (Recommended)

```bash
# 1. Download LJSpeech (takes 5-10 minutes)
cd recipes/ljspeech
bash download_ljspeech.sh

# 2. Verify download
ls -lh LJSpeech-1.1/
# Should show:
# - wavs/ (13,100 files)
# - metadata.csv
# - README

# 3. Start training
cd vits_single_speaker_optimized
python train_vits_optimized.py
```

**Download Time**: 5-10 minutes (depending on internet speed)
**Training Time**: 2-3 days on RTX 3090/4090

---

## Creating Your Own Dataset

Want to use your own voice? Here's how:

### 1. **Recording Requirements**
- Quiet room (carpeted, curtains help)
- Good microphone (Blue Yeti, Audio-Technica AT2020, or better)
- Pop filter
- 6-12 inches from microphone
- Consistent speaking style

### 2. **What to Record**
- Minimum: 3 hours (1,500-2,000 sentences)
- Recommended: 10+ hours (5,000+ sentences)
- Use diverse text (news, books, conversations)

### 3. **Recording Script Sources**
- Harvard Sentences
- TIMIT prompts
- Project Gutenberg books
- News articles

### 4. **Post-Processing**
```bash
# Normalize volume
ffmpeg-normalize input.wav -o output.wav -ar 22050

# Remove silence
sox input.wav output.wav silence 1 0.1 1% reverse silence 1 0.1 1% reverse

# Convert to correct format
ffmpeg -i input.wav -ar 22050 -ac 1 -sample_fmt s16 output.wav
```

### 5. **Create Metadata**
Create `metadata.csv`:
```
audio001|This is the raw text.|This is the normalized text.
audio002|I have 5 apples.|I have five apples.
```

### 6. **Transcription Tools**
- **Manual**: Best quality but slow
- **Whisper AI**: Fast, very accurate
- **Rev.com**: Professional service ($1.25/min)

---

## Support & Resources

- **LJSpeech**: https://keithito.com/LJ-Speech-Dataset/
- **OpenSLR**: https://openslr.org/resources.php
- **Hugging Face**: https://huggingface.co/datasets?task_categories=text-to-speech
- **Coqui TTS Docs**: https://docs.coqui.ai/

---

**Recommendation**: Start with **LJSpeech** for your first model. It's the industry standard, free, and already configured in this recipe. Once you have a working model, you can experiment with other datasets or record your own.