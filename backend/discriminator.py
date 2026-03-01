import torch
import torch.nn as nn
import torch.nn.functional as F

class Discriminator(nn.Module):
    def __init__(self, vocab_size, embed_size=128, num_filters=100, filter_size=3):
        super(Discriminator, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embed_size)

        self.conv = nn.Conv1d(
            in_channels=embed_size,
            out_channels=num_filters,
            kernel_size=filter_size
        )

        self.fc = nn.Linear(num_filters, 1)

    def forward(self, x):
        # x: (batch_size, seq_len)

        x = self.embedding(x)  # (batch, seq_len, embed)
        x = x.permute(0, 2, 1)  # (batch, embed, seq_len)

        x = F.relu(self.conv(x))  # (batch, num_filters, L)
        x = F.max_pool1d(x, x.size(2)).squeeze(2)  # (batch, num_filters)

        x = torch.sigmoid(self.fc(x))  # (batch, 1)

        return x