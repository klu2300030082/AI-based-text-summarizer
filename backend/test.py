from dataset_loader import load_small_dataset

articles, summaries = load_small_dataset()

print("Sample Article:\n", articles[0])
print("\nSample Summary:\n", summaries[0])

from dataset_loader import load_small_dataset
from preprocess import build_vocab

articles, summaries = load_small_dataset(limit=2000)

print("Building vocabulary...")

vocab = build_vocab(articles + summaries)

print("Vocabulary size:", len(vocab))

import torch
from generator import Generator
from preprocess import build_vocab
from dataset_loader import load_small_dataset

articles, summaries = load_small_dataset(limit=1000)

vocab = build_vocab(articles + summaries)

model = Generator(len(vocab))

print("Generator created successfully!")

from discriminator import Discriminator

discriminator = Discriminator(len(vocab))

print("Discriminator created successfully!")