import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); sd=m.state_dict()
torch.set_printoptions(precision=2, sci_mode=False, linewidth=150)
def show(k,ch):
    w=sd[k]; print(k, tuple(w.shape)); print(" channel",ch, w[ch].reshape(-1))
    print(" channel norm", w[ch].norm().item(), "median channel norm", w.reshape(w.shape[0],-1).norm(dim=1).median().item())
    flat=w.reshape(w.shape[0],-1)
    c=w.reshape(w.shape[0],-1)[:,(w[0].numel()//2)]
    print(" center taps median abs", c.abs().median().item(), "99pct", torch.quantile(c.abs(),0.99).item())
show('blocks.1.1.conv_dw.weight',71)
show('blocks.6.0.conv_dw.weight',754)
show('blocks.5.1.conv_dw.weight',896)
b=sd['blocks.1.1.conv_dw.bias']; print("bias ch71", b[71].item(), "median bias", b.median().item())
