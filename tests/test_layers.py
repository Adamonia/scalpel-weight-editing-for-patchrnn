"""Tests of edit_vector and edit_layers. Run: python tests/test_layers.py (a few seconds)"""
import os
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scalpel import Session, dispatch  # noqa: E402

TASK = """
import torch
def load_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.BatchNorm1d(8), torch.nn.ReLU(), torch.nn.Linear(8, 3)).eval()
def load_data():
    torch.manual_seed(1)
    x = torch.randn(300, 6)
    return {'inputs': x.numpy(), 'y': (x[:, 0] > 0).long().numpy() + (x[:, 1] > 1).long().numpy()}
def forward(m, x):
    return m(torch.as_tensor(x))
def guard(part, before, after):
    return True
"""
d = tempfile.mkdtemp()
open(os.path.join(d, 't.py'), 'w').write(TASK)
s = Session.create(os.path.join(d, 'r'), os.path.join(d, 't.py'), device='cpu', offline=False)
w0 = {k: v.clone() for k, v in s.model.state_dict().items()}
x = torch.randn(20, 6)
y0 = s.model(x).detach()
f = [.5, 2., 1., 4., .25, 1., 3., .1]
r = dispatch(s, 'edit_layers', {'edits': [
    {'op': 'vector', 'name': '0.weight', 'axis': 0, 'mode': 'scale', 'values': f},
    {'op': 'vector', 'name': '0.bias', 'axis': 0, 'mode': 'scale', 'values': f},
    {'op': 'vector', 'name': '1.running_mean', 'axis': 0, 'mode': 'scale', 'values': f},
    {'op': 'vector', 'name': '1.running_var', 'axis': 0, 'mode': 'scale', 'values': [v * v for v in f]}]})
assert r['parameters_edited'] == 4 and torch.allclose(s.model(x), y0, atol=1e-3)
print('ok 1: a coordinated edit of weights and buffers keeps the function')
dispatch(s, 'rollback')
assert all(torch.equal(v, w0[k]) for k, v in s.working().state_dict().items())
print('ok 2: rollback restores every layer and buffer')
r = dispatch(s, 'edit_layers', {'edits': [{'op': 'vector', 'name': '0.bias', 'values': f}, {'op': 'vector', 'name': '3.bias', 'values': f}]})
assert 'error' in r and all(torch.equal(v, w0[k]) for k, v in s.working().state_dict().items())
print('ok 3: if one layer edit is wrong, none is kept')
r = dispatch(s, 'edit_vector', {'name': '3.weight', 'axis': 1, 'values': f})
assert torch.allclose(s.working()[3].weight, w0['3.weight'] * torch.tensor(f))
print('ok 4: edit_vector on the second dimension')
dispatch(s, 'rollback')
new = (w0['0.weight'] * 2).tolist()
dispatch(s, 'edit_layers', {'edits': [{'op': 'tensor', 'name': '0.weight', 'mode': 'set', 'value': new}]})
assert torch.allclose(s.working()[0].weight, w0['0.weight'] * 2)
dispatch(s, 'rollback')
r = dispatch(s, 'edit_layers', {'edits': [{'op': 'tensor', 'name': '0.weight', 'mode': 'set', 'value': new[:3]}]})
assert 'error' in r and torch.equal(s.working()[0].weight, w0['0.weight'])
print('ok 5: a tensor edit takes a list of numbers with the shape of the region')
