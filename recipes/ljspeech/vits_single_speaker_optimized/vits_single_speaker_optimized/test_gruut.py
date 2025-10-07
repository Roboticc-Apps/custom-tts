"""Test Gruut phonemizer"""
from gruut import sentences

text = "Hello, this is a test."
result = list(sentences(text, lang='en-us'))
print(f"Sentences: {len(result)}")
print("Words:")
for sent in result:
    for w in sent:
        if w.is_word:
            print(f"  {w.text} -> {w.phonemes}")
