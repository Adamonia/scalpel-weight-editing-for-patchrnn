import torch,json,os,numpy as np,subprocess
from model import stored
old=torch.load("weights.pt");new=torch.load("new.pt");ops=[];sim={}
refitted=lambda n:n.endswith("conv_pwl.weight") or n=="blocks.0.0.conv_pw.weight"
for n,t in new.items():
    if t.dim()==1: ops.append(dict(op="vector",name=n,axis=0,mode="set",values=t.tolist()));sim[n]=t.clone();continue
    w=old[n].clone();q=stored(t);lo,hi=t.min(),t.max();sh=t.shape;two=sh[1]>1
    if not refitted(n):
        W=w.flatten(2).norm(dim=2) if t.dim()==4 else w.abs();N=t.flatten(2).norm(dim=2) if t.dim()==4 else t.abs()
        L=torch.log(N/W);L[~torch.isfinite(L)]=float("nan");a=torch.zeros(sh[0]);b=torch.zeros(sh[1])
        for _ in range(6):
            a=torch.nan_to_num((L-b).nanmedian(1)[0])
            if two: b=torch.nan_to_num((L-a[:,None]).nanmedian(0)[0])
        for ax,v in ((0,a),(1,b)):
            v=v.exp()
            if (v-1).abs().max()>1e-6:
                ops.append(dict(op="vector",name=n,axis=ax,mode="scale",values=v.tolist()));w=w*v.view([-1 if i==ax else 1 for i in range(t.dim())])
    s=(hi.clamp(min=0)-lo.clamp(max=0))/63
    bad=(torch.round(w/s)!=torch.round(q/s))|(w>hi)|(w<lo)
    bad.view(-1)[torch.stack([t.argmin(),t.argmax()])]=True
    if refitted(n): bad[:]=True
    tgt=q.clone();tgt[t==hi]=hi;tgt[t==lo]=lo
    swap=two and sh[0]>sh[1];B=bad.flatten(2) if t.dim()==4 else bad[...,None];V=tgt.flatten(2) if t.dim()==4 else tgt[...,None];ks=sh[2] if t.dim()==4 else 0
    k0=len(ops)
    for p in range(B.shape[2]):
        for r in range(sh[1] if swap else sh[0]):
            bb,vv=(B[:,r,p],V[:,r,p]) if swap else (B[r,:,p],V[r,:,p]);js=torch.where(bb)[0]
            if not len(js): continue
            u,inv=vv[js].unique(return_inverse=True)
            for z in range(len(u)):
                J=js[inv==z].tolist();ops.append(dict(op="tensor",name=n,mode="set",value=u[z].item(),index=([J,r] if swap else [r,J])+([p//ks,p%ks] if ks else [])))
    w[bad]=tgt[bad];sim[n]=w
    print(n,"explicit",int(bad.sum()),"/",t.numel(),"ops",len(ops)-k0,"quant diff",float((stored(w)-q).abs().max()/s))
torch.save(sim,"sim.pt");json.dump(ops,open("edit.json","w"));print(len(ops),os.path.getsize("edit.json")/1e6)
