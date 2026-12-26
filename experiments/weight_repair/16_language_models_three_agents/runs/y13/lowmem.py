import sys; sys.path.insert(0,'/home/claude/runs14/y13')
import torch, model as M
def load_low():
    m = M.make()
    sd = torch.load('/home/claude/runs14/y13/weights.pt', weights_only=True, mmap=True)
    own = dict(m.named_parameters()); own.update(dict(m.named_buffers()))
    with torch.no_grad():
        for k, v in sd.items():
            own[k].copy_(v.to(own[k].dtype))
    del sd
    return m.eval().requires_grad_(False)
