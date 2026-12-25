import sys; sys.path.insert(0,'/home/claude/runs7/r01')
import torch, numpy as np
from model import load
torch.set_grad_enabled(False)
m = load()
def cosmat(W):
    A = W.flatten(1); A = A/A.norm(dim=1,keepdim=True); C = A@A.T; C.fill_diagonal_(0); return C
for name,t in [("f0",m.f[0].weight),("f3",m.f[3].weight),("f6",m.f[6].weight),("f9",m.f[9].weight),("fc",m.fc.weight)]:
    C = cosmat(t); i,j = np.unravel_index(C.abs().argmax().item(), C.shape)
    print(name, "max |cos| %.3f between %d and %d; n pairs >0.8: %d" % (C.abs().max(), i, j, int((C.abs()>0.8).sum())//2))
    # per-filter tap pattern: fraction of energy in mean (DC) component
    A = t.flatten(1) if name!="fc" else None
    if name!="fc":
        dc = t.mean(-1) if t.dim()==3 else t
        ratio = (dc.norm(dim=-1).squeeze(-1)/(t.norm(dim=-1)+1e-9)).squeeze(-1) if t.dim()==3 else None
        print("   DC energy ratio max %.3f at %d" % (ratio.max(), int(ratio.argmax())))
W0 = m.f[0].weight[:,0,:]
spec = torch.fft.rfft(W0, n=256).abs()
print("conv0 filter peak freq idx", spec.argmax(1).tolist())
print("conv0 filter spectral peak values", spec.max(1)[0].numpy().round(2).tolist())
