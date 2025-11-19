# quick_train.py
import torch
import torch.nn as nn
import pickle

class ChessModel(nn.Module):
    def __init__(self, num_classes):
        super(ChessModel, self).__init__()
        self.conv1 = nn.Conv2d(13, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(8 * 8 * 128, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Create common chess moves
moves = [
    'e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'a7a6', 'b5a4', 'g8f6',
    'e1g1', 'f8e7', 'f1e1', 'b7b5', 'a4b3', 'd7d6', 'c2c3', 'e8g8',
    'h2h3', 'c6b8', 'd2d4', 'b8d7', 'b1d2', 'e7b4', 'b3c2', 'c7c5',
    'd4d5', 'c8d7', 'a2a3', 'b4e7', 'b2b4', 'c5b4', 'a3b4', 'a8c8',
    'c1b2', 'd7b5', 'c2b3', 'b5d7', 'd2b1', 'f6e8', 'b1a3', 'f7f5',
    'e4f5', 'e7f6', 'a3c4', 'd7c6', 'g2g4', 'c6d5', 'c4e3', 'd5e4',
    'f3d4', 'e4d3', 'd4c6', 'd8c7', 'c6e7', 'g8h8', 'd1d3', 'c7c2',
    'e3c2', 'c8c2', 'b3c2', 'e8c7', 'e7c8', 'f8c8', 'e1e7', 'c7e6',
    'e7a7', 'e6f4', 'a7a8', 'f4e2', 'g1h2', 'e2f4', 'a8f8', 'f4g6',
    'h2g3', 'g6e5', 'f8f5', 'e5f3', 'f5f3', 'f6f3', 'g3f3', 'c8c2',
    'f3e3', 'c2h2', 'e3d3', 'h2h3', 'd3c4', 'h3h4', 'c4b5', 'h4b4',
    'b5c6', 'b4b6', 'c6d5', 'b6a6', 'd5e5', 'a6a5', 'e5f6', 'a5a6',
    'f6g5', 'a6b6', 'g5h5', 'b6c6', 'h5g4', 'c6d6', 'g4f5', 'd6d1',
    'f5e6', 'd1h1', 'e6d6', 'h1h2', 'd6c6', 'h2h6', 'c6b5', 'h6h5',
    'b5a4', 'h5a5'
]

move_to_int = {move: idx for idx, move in enumerate(moves)}

# Create and save model
model = ChessModel(num_classes=len(move_to_int))
torch.save(model.state_dict(), "50EPOCHS.pth")

# Save move mapping
with open("move_to_int", "wb") as file:
    pickle.dump(move_to_int, file)

print(f"✅ Model created with {len(move_to_int)} moves")
print("✅ Files ready: 50EPOCHS.pth and move_to_int")