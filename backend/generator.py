import torch
import torch.nn as nn
import torch.nn.functional as F

class Generator(nn.Module):
    def __init__(self, vocab_size, embed_size=128, hidden_size=256):
        super(Generator, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        output, hidden = self.lstm(x, hidden)
        logits = self.fc(output)
        return logits, hidden

    def generate(self, start_token, max_length=20):
        generated = [start_token]
        input_token = torch.tensor([[start_token]])

        hidden = None

        for _ in range(max_length):
            logits, hidden = self.forward(input_token, hidden)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            next_token = torch.argmax(probs, dim=-1)

            generated.append(next_token.item())
            input_token = next_token.unsqueeze(0)

        return generated