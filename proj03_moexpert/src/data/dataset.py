import numpy as np
import torch
from torch.utils.data import Dataset

class GaitDataset(Dataset):
    def __init__(self, X, y, transform=None):
        self.X = torch.FloatTensor(X).permute(0,2,1)  # (N,C,T) for Conv1d
        self.y = torch.LongTensor(y)
        self.transform = transform
    def __len__(self): return len(self.X)
    def __getitem__(self, idx):
        x, y = self.X[idx], self.y[idx]
        if self.transform: x = self.transform(x)
        return x, y

class ContinuousGaitDataset(Dataset):
    """Dataset that returns sequences for gate weight analysis."""
    def __init__(self, X, y, subjects, seq_len=20):
        self.X = torch.FloatTensor(X).permute(0,2,1)
        self.y = torch.LongTensor(y)
        self.subjects = subjects
        self.seq_len = seq_len
    def __len__(self): return max(0, len(self.X) - self.seq_len)
    def __getitem__(self, idx):
        return self.X[idx:idx+self.seq_len], self.y[idx:idx+self.seq_len]
