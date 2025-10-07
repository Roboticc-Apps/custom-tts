"""Test Gruut phonemizer"""
from gruut import sentences

text = "Hello, this is a test."
result = list(sentences(text, lang='en-us'))
print(f"Sentences: {len(result)}")
print("All words:")
for sent in result:
    for w in sent:
        print(f"  Type: {type(w).__name__}, Text: {w.text}, Phonemes: {getattr(w, 'phonemes', 'N/A')}")
