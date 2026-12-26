import sys
sys.path.insert(0,'/home/claude/runs14/y23')
import torch
import model as M
def load_lean():
    with torch.device('meta'):
        m = M.make()
    sd = torch.load('/home/claude/runs14/y23/weights.pt', weights_only=True, mmap=True)
    sd2 = {k: v.float() for k, v in sd.items()}
    del sd
    m.load_state_dict(sd2, assign=True)
    return m.eval().requires_grad_(False), sd2
