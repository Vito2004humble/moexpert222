import numpy as np, json
from pathlib import Path

class Normalizer:
    def __init__(self):
        self.mean = None; self.std = None; self.fitted = False
    def fit(self, X):
        self.mean = X.mean(axis=(0,1)); self.std = X.std(axis=(0,1))
        self.std[self.std < 1e-8] = 1.0; self.fitted = True; return self
    def transform(self, X):
        assert self.fitted; return (X - self.mean) / self.std
    def fit_transform(self, X):
        self.fit(X); return self.transform(X)
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path,'w') as f: json.dump({'mean':self.mean.tolist(),'std':self.std.tolist()}, f, indent=2)
    def load(self, path):
        with open(path) as f: s = json.load(f)
        self.mean = np.array(s['mean']); self.std = np.array(s['std']); self.fitted = True; return self
