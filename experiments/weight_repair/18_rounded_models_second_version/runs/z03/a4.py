import torch,numpy as np,copy,time,sys,json
from model import *
# streamed sequential BN re-estimation (small chunks). usage: a4.py cv VARIANT | a4.py build
class Stop(Exception):pass
x,y,c,_=diag();x=np.asarray(x);y=torch.tensor(np.array(y));m0=load();CH=10
def stats(fn,bn,X):
    acc=[0,0,0]
    def pre(k,i):
        t=i[0].transpose(0,1).flatten(1);acc[0]+=t.shape[1];acc[1]=acc[1]+t.sum(1).double();acc[2]=acc[2]+(t**2).sum(1).double();raise Stop
    h=bn.register_forward_pre_hook(pre)
    for t in X:
        try:fn(t)
        except Stop:pass
    h.remove();mu=acc[1]/acc[0];return mu.float(),(acc[2]/acc[0]-mu**2).clamp(min=0).float()
@torch.no_grad()
def recal(xs,variant):
    m=copy.deepcopy(m0);M=torch.tensor([.485,.456,.406]).view(1,3,1,1);S=torch.tensor([.229,.224,.225]).view(1,3,1,1)
    X=[((torch.from_numpy(xs[i:i+CH]).permute(0,3,1,2).float()/255-M)/S) for i in range(0,len(xs),CH)]
    stages=[(lambda t:F.relu6(m.bn1(m.conv_stem(t))),[m.bn1])]
    for g in m.blocks:
        for b in g:stages.append((b,[k for k in b.children() if isinstance(k,nn.BatchNorm2d)]))
    stages.append((lambda t:F.relu6(m.bn2(m.conv_head(t))),[m.bn2]))
    for fn,bns in stages:
        for bn in bns:
            mu,v=stats(fn,bn,X);o=bn.running_var.clone()
            if variant!='var':bn.running_mean.copy_(mu)
            if variant!='mean':bn.running_var.copy_(torch.maximum(v,.25*o) if variant=='floor' else v)
        X=[fn(t) for t in X]
    return m
@torch.no_grad()
def pred(m,xs):return torch.cat([forward(m,xs[i:i+CH]) for i in range(0,len(xs),CH)])
if __name__=='__main__':
    t0=time.time()
    if sys.argv[1]=='cv':
        pm=torch.randperm(300,generator=torch.Generator().manual_seed(0)).numpy();f=[pm[:150],pm[150:]];L=torch.zeros(300,100)
        for i in(0,1):L[f[1-i]]=pred(recal(x[f[i]],sys.argv[2]),x[f[1-i]])
        print(sys.argv[2],"heldout acc",(L.argmax(1)==y).float().mean().item(),"ce",F.cross_entropy(L,y).item(),"overpred",torch.bincount(L.argmax(1)).topk(5)[0].tolist())
    else:
        m=recal(x,'floor');E=[]
        for n,b in m.named_modules():
            if isinstance(b,nn.BatchNorm2d):
                for q in('running_mean','running_var'):E.append(dict(op='vector',name=n+'.'+q,axis=0,mode='set',values=getattr(b,q).tolist()))
        json.dump(E,open('edit_bn.json','w'));print(len(E),'edits')
    print(f"{time.time()-t0:.0f}s")
