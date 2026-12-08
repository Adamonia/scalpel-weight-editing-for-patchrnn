"""Task file of the example. Run train.py first. Then:  scalpel init --run runs/tiny --task examples/tiny_text/task.py"""
import numpy as np
import torch

from model import TinyText


def load_model():
    m = TinyText()
    m.load_state_dict(torch.load('model.pt', map_location='cpu'))
    return m


def load_data():
    d = np.load('data.npz')
    return {'inputs': d['x'], 'y': d['y'], 'counts': {'embed.weight': d['counts']},
            'class_names': ['class 0', 'class 1']}


def describe(i):
    x = np.load('data.npz')['x'][i]
    return 'tokens: ' + ' '.join(str(t) for t in x)
