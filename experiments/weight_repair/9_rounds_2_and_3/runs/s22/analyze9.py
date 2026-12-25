import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import torch, numpy as np
from model import load, pack, diag
m = load(); x,y,names,text = diag(); y=np.array(y)
cap={}
def hook(name):
    def f(mod,inp,out): cap[name]=(out[0] if isinstance(out,tuple) else out).detach()
    return f
m.enc.layers[0].register_forward_hook(hook('l0')); m.enc.layers[1].register_forward_hook(hook('l1'))
with torch.no_grad():
    ids=pack(list(x)); lg=m(ids)
wm=ids[2]!=0
with torch.no_grad():
    wv = m.word_vecs(ids)
    pooled = (cap['l1']*wm[...,None]).sum(1)/wm.sum(1,keepdim=True)
for nm,t in [('wordvec',wv),('l0',cap['l0']),('l1',cap['l1'])]:
    tv=t[wm]; print(nm, "rms per token", tv.pow(2).mean(1).sqrt().mean().item(), "max abs", tv.abs().max().item())
pm=pooled.numpy(); mu=pm.mean(0); sd=pm.std(0)
print("pooled dims: top |mean|", np.argsort(-np.abs(mu))[:6], np.sort(-np.abs(mu))[:6].round(2))
print("pooled dims: top std", np.argsort(-sd)[:6], np.sort(-sd)[:6].round(2))
print("pooled median std", np.median(sd).round(3))
# logits per class averaged
lgn=lg.detach().numpy(); print("mean logit per class top", np.argsort(-lgn.mean(0))[:6], np.sort(-lgn.mean(0))[:6].round(2))
