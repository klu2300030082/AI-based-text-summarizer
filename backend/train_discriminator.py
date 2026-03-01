import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from dataset_loader import load_small_dataset
from preprocess import build_vocab, numericalize, pad_sequences
from generator import Generator
from discriminator import Discriminator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Load Dataset
# ---------------------------
articles, summaries = load_small_dataset(limit=500)

# Build Vocabulary
vocab = build_vocab(articles + summaries)
vocab_size = len(vocab)

# ---------------------------
# Load Pretrained Generator
# ---------------------------
generator = Generator(vocab_size).to(device)
generator.load_state_dict(torch.load("pretrained_generator.pth"))
generator.eval()

# ---------------------------
# Prepare Real Summaries
# ---------------------------
real_sequences = []
for summary in summaries:
    seq = numericalize(summary, vocab)
    real_sequences.append(seq)

# ---------------------------
# Generate Fake Summaries
# ---------------------------
fake_sequences = []
for _ in range(len(summaries)):
    fake = generator.generate(start_token=vocab["<SOS>"], max_length=15)
    fake_sequences.append(fake)

# ---------------------------
# Pad BOTH to Same Length
# ---------------------------
real_padded = pad_sequences(real_sequences)
fake_padded = pad_sequences(fake_sequences)

max_len = max(real_padded.size(1), fake_padded.size(1))

if real_padded.size(1) < max_len:
    pad_size = max_len - real_padded.size(1)
    real_padded = F.pad(real_padded, (0, pad_size))

if fake_padded.size(1) < max_len:
    pad_size = max_len - fake_padded.size(1)
    fake_padded = F.pad(fake_padded, (0, pad_size))

real_padded = real_padded.to(device)
fake_padded = fake_padded.to(device)

# ---------------------------
# Labels
# ---------------------------
real_labels = torch.ones(real_padded.size(0), 1).to(device)
fake_labels = torch.zeros(fake_padded.size(0), 1).to(device)

# Combine
inputs = torch.cat([real_padded, fake_padded], dim=0)
labels = torch.cat([real_labels, fake_labels], dim=0)

# ---------------------------
# Initialize Discriminator
# ---------------------------
discriminator = Discriminator(vocab_size).to(device)

criterion = nn.BCELoss()
optimizer = optim.Adam(discriminator.parameters(), lr=0.001)

# ---------------------------
# Training Loop
# ---------------------------
epochs = 3

for epoch in range(epochs):
    discriminator.train()

    optimizer.zero_grad()

    outputs = discriminator(inputs)
    loss = criterion(outputs, labels)

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item()}")

# Save model
torch.save(discriminator.state_dict(), "trained_discriminator.pth")

print("Discriminator training complete!")