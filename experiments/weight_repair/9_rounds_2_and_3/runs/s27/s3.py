# 1) damage per layer (quantise one layer only); 2) cross-layer equalisation (CLE) + bias correction (BC)
from lib import *
import copy,sys
SQ=M.stored; ident=lambda w,bits=6:w
m=M.load(); L=dict(layers(m)); names_=list(L)
M.stored=ident
# activation maxima before ReLU6
pm={}
hs=[c.register_forward_hook(lambda c,i,o,n=n: pm.__setitem__(n,torch.maximum(pm.get(n,torch.full((o.shape[1],),-9e9)),o.amax((0,2,3)))) ) for n,c in L.items() if n!='classifier']
run(m); [h.remove() for h in hs]; torch.save(pm,'premax.pt')
W={n:c.weight.data.clone() for n,c in L.items()}; B={n:c.bias.data.clone() for n,c in L.items()}
S_out={n:torch.ones(len(B[n])) for n in names_}
# nodes: (producers, consumers, clipped?)
nodes=[]; nodes.append((['conv_stem'],['blocks.0.0.conv_dw'],1)); nodes.append((['blocks.0.0.conv_dw'],['blocks.0.0.conv_pw'],1))
blk=[n[:-8] for n in names_ if n.endswith('conv_pwl')]
prod=['blocks.0.0.conv_pw']; cons=[]
for b in blk:
    nodes.append(([b+'conv_pw'],[b+'conv_dw'],1)); nodes.append(([b+'conv_dw'],[b+'conv_pwl'],1))
    cons.append(b+'conv_pw'); mod=m.get_submodule(b[:-1])
    if getattr(mod,'has_skip',False): prod.append(b+'conv_pwl')
    else: nodes.append((prod,cons,0)); prod=[b+'conv_pwl']; cons=[]
nodes.append((prod,['conv_head'],0)); nodes.append((['conv_head'],['classifier'],1))
for p,c,k in nodes:
    if not k: print(p,'->',c)
dw=lambda n:n.endswith('conv_dw')
sh=lambda v,w:v.view(-1,*[1]*(w.dim()-1))
rin=lambda n: W[n].flatten(1).abs().amax(1) if dw(n) else W[n].transpose(0,1).flatten(1).abs().amax(1)
def scale(p,c,s):
    for n in p: W[n]*=sh(s,W[n]); B[n]*=s; S_out[n]*=s
    for n in c:
        if dw(n): W[n]/=sh(s,W[n])
        else: W[n]/=s.view(1,-1,*[1]*(W[n].dim()-2))
for it in range(30):
    for p,c,k in nodes:
        # ranges relative to the range of each tensor
        rp=torch.stack([W[n].flatten(1).abs().amax(1)/W[n].abs().max() for n in p]).amax(0).clamp(min=1e-6)
        rc=torch.stack([rin(n)/W[n].abs().max() for n in c]).amax(0).clamp(min=1e-6)
        s=(rc/rp).sqrt()
        if k:
            n=p[0]; tot=S_out[n]*s; M0=pm[n]
            hi=torch.where(M0>0,5.99/M0.clamp(min=1e-6),torch.tensor(1e4)); hi=torch.where(M0>=5.99,torch.tensor(1.),hi)
            lo=torch.where(M0>=6,torch.tensor(1.),torch.tensor(1e-4))
            s=torch.minimum(torch.maximum(tot,lo),hi)/S_out[n]
        scale(p,c,s)
def put(mm):
    for n,c in layers(mm): c.weight.data=W[n].clone(); c.bias.data=B[n].clone()
e=copy.deepcopy(m); put(e)
fl=torch.load('float_logits.pt'); a=run(e); print('CLE float acc',acc(a),'max logit diff',(a-fl).abs().max().item(),flush=True)
M.stored=SQ; print('CLE quant acc',acc(run(e)),flush=True)
for n in names_:
    w=W[n]; q=SQ(w); print(f"{n:22s} relerr {((q-w).norm()/w.norm()):.3f} step {(w.max()-w.min())/63:.4f}")
torch.save((W,B,S_out,nodes),'cle.pt')
# one-layer damage on the original model
if len(sys.argv)>1:
    M.stored=ident
    for n in names_:
        o=L[n].weight.data; L[n].weight.data=SQ(o); r=run(m,150); print('only',n,round(acc(r),3),flush=True); L[n].weight.data=o
