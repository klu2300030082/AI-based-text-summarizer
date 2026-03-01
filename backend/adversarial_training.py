import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from dataset_loader import load_small_dataset
from preprocess import build_vocab
from generator import Generator
from discriminator import Discriminator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load small dataset
articles, summaries = load_small_dataset(limit=500)

# Build vocab
vocab = build_vocab(articles + summaries)
vocab_size = len(vocab)

# Load pretrained models
generator = Generator(vocab_size).to(device)
generator.load_state_dict(torch.load("pretrained_generator.pth"))

discriminator = Discriminator(vocab_size).to(device)
discriminator.load_state_dict(torch.load("trained_discriminator.pth"))

g_optimizer = optim.Adam(generator.parameters(), lr=0.0005)
criterion = nn.BCELoss()

epochs = 3

for epoch in range(epochs):

    generator.train()
    total_g_loss = 0

    for _ in range(100):  # small number of adversarial steps

        # Generate fake summary
        fake_seq = generator.generate(start_token=vocab["<SOS>"], max_length=15)
        fake_tensor = torch.tensor(fake_seq).unsqueeze(0).to(device)

        # Discriminator evaluates
        reward = discriminator(fake_tensor)

        # Generator wants discriminator to output 1 (real)
        target = torch.ones_like(reward)

        g_loss = criterion(reward, target)

        g_optimizer.zero_grad()
        g_loss.backward()
        g_optimizer.step()

        total_g_loss += g_loss.item()

    print(f"Epoch {epoch+1}/{epochs}, Generator Loss: {total_g_loss/100}")

torch.save(generator.state_dict(), "gan_generator_final.pth")

print("Adversarial training complete!")