"""Make a synthetic dataset and train the example model (about 15 seconds on a CPU).

Words 0-49 point to class 1, words 50-99 to class 0, the other words are noise. The training data use
noise words 100-1199 only, the test data use noise words 100-1999. Thus about 800 rows of the embedding
table are never trained and keep their random start values: a defect that a weight edit can find.
Writes model.pt and data.npz next to this file.
"""
import os

import numpy as np
import torch

from model import TinyText

HERE = os.path.dirname(os.path.abspath(__file__))


def make(n, noise_hi, rng):
    y = rng.integers(0, 2, n)
    x = rng.integers(100, noise_hi, (n, 20))
    for i in range(n):
        k = rng.integers(1, 3)                      # one or two signal words
        pos = rng.choice(20, k, replace=False)
        x[i, pos] = rng.integers(0, 50, k) + (0 if y[i] == 1 else 50)
    return x, y


def main():
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    xtr, ytr = make(4000, 1200, rng)
    xte, yte = make(3000, 2000, rng)
    m = TinyText()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    X, Y = torch.as_tensor(xtr), torch.as_tensor(ytr)
    for epoch in range(8):
        perm = torch.randperm(len(X))
        for a in range(0, len(X), 64):
            b = perm[a:a + 64]
            loss = torch.nn.functional.cross_entropy(m(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        acc = (m(torch.as_tensor(xte)).argmax(1).numpy() == yte).mean()
    counts = np.bincount(xtr.ravel(), minlength=2000)       # training count of each embedding row
    torch.save(m.state_dict(), os.path.join(HERE, 'model.pt'))
    np.savez(os.path.join(HERE, 'data.npz'), x=xte, y=yte, counts=counts)
    print('test accuracy %.3f; untrained rows: %d' % (acc, (counts == 0).sum()))


if __name__ == '__main__':
    main()
