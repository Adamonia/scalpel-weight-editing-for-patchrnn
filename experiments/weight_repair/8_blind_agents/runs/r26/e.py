import model as M, torch, numpy as np
torch.set_grad_enabled(False)
q=M.stored
x,y,c,t=M.diag();y=torch.tensor(np.asarray(y))
def ev(m,quant):
    M.stored=q if quant else (lambda w,bits=6:w)
    o=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)]); M.stored=q
    return round((o.argmax(1)==y).float().mean().item(),3)
def amax(m,n):
    acc=[];h=dict(m.named_modules())[n].register_forward_hook(lambda mod,i,o:acc.append(o.amax((0,2,3))))
    M.stored=lambda w,bits=6:w
    for i in range(0,300,50): M.forward(m,x[i:i+50])
    M.stored=q;h.remove();return torch.stack(acc).amax(0)
# pairs: (first, second, relu6 between)
P=[("conv_stem","blocks.0.0.conv_dw",1),("blocks.0.0.conv_dw","blocks.0.0.conv_pw",1),("blocks.0.0.conv_pw","blocks.1.0.conv_pw",0),("blocks.1.0.conv_pw","blocks.1.0.conv_dw",1),("blocks.1.0.conv_dw","blocks.1.0.conv_pwl",1)]
def cle(mode,pairs,iters=20,cap=None):
    m=M.load();d=dict(m.named_modules())
    for it in range(iters):
        for a,b,relu in pairs:
            A,B=d[a],d[b];n=A.weight.shape[0];dw=B.groups>1
            r1=A.weight.abs().flatten(1).amax(1)
            r2=B.weight.abs().flatten(1).amax(1) if dw else B.weight.abs().amax((0,2,3))
            s=torch.where((r1>1e-3)&(r2>1e-3),(r2/r1.clamp(min=1e-12)).sqrt(),torch.ones(n))
            if relu and mode!="free":
                mx=amax(m,a)
                if mode=="exact": s=torch.where(mx<=6,torch.minimum(s,6/mx.clamp(min=1e-3)),torch.ones(n))
                if mode=="up":   s=torch.where(mx<=6,torch.minimum(s,6/mx.clamp(min=1e-3)),s.clamp(max=1))
            A.weight*=s.view(-1,1,1,1);A.bias*=s
            if dw: B.weight/=s.view(-1,1,1,1)
            else: B.weight/=s.view(1,-1,1,1)
        if mode!="free" and it==3: break
    return m
m0=M.load();print("orig",ev(m0,0),ev(m0,1))
for mode in ["free","exact","up"]:
    for k,pr in [("all",P),("first2",P[:2]),("b1",P[3:]),("stem",P[:1])]:
        m=cle(mode,pr);print(mode,k,"float",ev(m,0),"q",ev(m,1),flush=True)
