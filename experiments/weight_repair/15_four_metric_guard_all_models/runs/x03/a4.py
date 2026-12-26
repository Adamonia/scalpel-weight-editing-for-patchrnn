import torch,numpy as np,model as M
x,y,c,t=M.diag();x=x[1::50].copy();d=torch.load('fixed.pt');S=M.stored
def feats(sd,quant):
    m=M.load()
    if sd is not None: m.load_state_dict(sd)
    M.stored=S if quant else (lambda w,bits=6:w);A={}
    for n,k in m.named_modules():
        if isinstance(k,(M.Conv,M.Lin)): k.register_forward_hook(lambda a,i,o,n=n:A.__setitem__(n,(o if n=='classifier' or 'pwl' in n or n=='blocks.0.0.conv_pw' else o.clamp(0,6)).transpose(0,1).flatten(1)[:,::7].half()))
    with torch.no_grad(): M.forward(m,x)
    M.stored=S;return A
r=torch.load('fixed.pt')['q'];o=M.load().state_dict();ref={}
for k in o: ref[k]=r[k] if k.endswith('weight') else o[k]*d['out'][k[:-5]]
R=feats(ref,False);a=feats(r,True);b=feats(torch.load('fixed2.pt'),True)
def st(p,q):
    p=p.float();q=q.float();p=p-p.mean(1,True);q=q-q.mean(1,True);return ((p*q).sum()/(p*p).sum()).item(),((q-p).pow(2).sum()/(p*p).sum()).item()
for n in R: print(f"{n:24s} cle: gain %.2f nsr %.2f | sum: gain %.2f nsr %.2f"%(*st(R[n],a[n]),*st(R[n],b[n])))
