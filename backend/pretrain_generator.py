import torch
import torch.nn as nn
import torch.optim as optim

from dataset_loader import load_small_dataset
from preprocess import build_vocab, numericalize, pad_sequences
from generator import Generator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load small dataset
articles, summaries = load_small_dataset(limit=1000)

# Build vocabulary
vocab = build_vocab(articles + summaries)
vocab_size = len(vocab)

# Convert summaries to numbers
summary_sequences = []
for summary in summaries:
    seq = numericalize(summary, vocab)
    seq = [vocab["<SOS>"]] + seq + [vocab["<EOS>"]]
    summary_sequences.append(seq)

# Pad sequences
padded = pad_sequences(summary_sequences)

# Prepare inputs and targets
inputs = padded[:, :-1]
targets = padded[:, 1:]

# Move to device
inputs = inputs.to(device)
targets = targets.to(device)

# Initialize model
model = Generator(vocab_size).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=vocab["<PAD>"])
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
epochs = 3

for epoch in range(epochs):
    model.train()

    optimizer.zero_grad()

    outputs, _ = model(inputs)

    outputs = outputs.reshape(-1, vocab_size)
    targets_flat = targets.reshape(-1)

    loss = criterion(outputs, targets_flat)

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item()}")

# Save pretrained generator
torch.save(model.state_dict(), "pretrained_generator.pth")

print("Pretraining complete!")