import torch
from torch import nn

class ConvBlock(nn.Module):
    """Finds patterns, then halves the picture's height and width."""
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.layers(x)

class EmotionCNN(nn.Module):
    """Log-mel grid (batch, 128, time) -> (batch, 2): valence and arousal."""
    def __init__(self, mean=0.0, std=1.0):
        super().__init__()
        self.register_buffer("mean", torch.tensor(float(mean)))   # saved with the weights
        self.register_buffer("std", torch.tensor(float(std)))
        self.blocks = nn.Sequential(
            ConvBlock(1, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(256, 2)

    def forward(self, grid):
        x = (grid - self.mean) / self.std
        x = self.blocks(x.unsqueeze(1))      # add a channel: (batch, 1, 128, time)
        x = x.mean(dim=(2, 3))               # average over pitch and time, so any length works
        return self.output(self.dropout(x))

if __name__ == "__main__":
    model = EmotionCNN()
    print("parameters:", sum(p.numel() for p in model.parameters()))
    for columns in [216, 431, 646]:          # 5, 10 and 15 seconds
        print(columns, model(torch.randn(4, 128, columns)).shape)
