import nltk
import torch
from collections import Counter
from torch.nn.utils.rnn import pad_sequence

nltk.download('punkt')

def tokenize(text):
    return nltk.word_tokenize(text.lower())

def build_vocab(texts, max_vocab_size=8000):
    counter = Counter()

    for text in texts:
        tokens = tokenize(text)
        counter.update(tokens)

    vocab = {"<PAD>":0, "<UNK>":1, "<SOS>":2, "<EOS>":3}

    most_common = counter.most_common(max_vocab_size)

    for word, _ in most_common:
        vocab[word] = len(vocab)

    return vocab

def numericalize(text, vocab):
    tokens = tokenize(text)
    return [vocab.get(token, vocab["<UNK>"]) for token in tokens]

def pad_sequences(sequences, pad_value=0):
    sequences = [torch.tensor(seq) for seq in sequences]
    return pad_sequence(sequences, batch_first=True, padding_value=pad_value)