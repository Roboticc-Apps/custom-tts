"""Debug tokenization"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.utils.text.tokenizer import TTSTokenizer

config = VitsConfig()
config.load_json('vits_ljspeech_single_speaker_optimized-October-03-2025_04+19AM-5b590819/config.json')
tokenizer, config = TTSTokenizer.init_from_config(config)

text = "Hello, this is a test of the trained voice model."
tokens = tokenizer.text_to_ids(text)
print(f"Text: {text}")
print(f"Tokens ({len(tokens)}): {tokens}")
if hasattr(tokenizer, "text_to_phonemes"):
    print(f"Phonemes: {tokenizer.text_to_phonemes(text)}")
