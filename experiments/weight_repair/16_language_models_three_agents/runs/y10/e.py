from model import *
import torch.nn.functional as F, time
m=load();X,y,names,text=diag();y=torch.tensor(y)
q=sorted(range(300),key=lambda i:len(X[i]));B=[]
for a in range(0,300,50):
    j=q[a:a+50];T=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[1]*(T-len(X[i])) for i in j]);B.append((j,x))
cache=[]
with torch.no_grad():
    for j,x in B:
        h=m.norm(m.word(x)+m.pos.weight[:x.shape[1]]);mk=(x!=1)[:,None,None];hs=[h]
        for l in m.layers: h=l(h,mk);hs.append(h)
        cache.append(hs)
def ev(start,fn):
    O=torch.zeros(300,193)
    with torch.no_grad():
        for (j,x),hs in zip(B,cache):
            mk=(x!=1)[:,None,None];h=hs[start]
            for i in range(start,12): h=fn(i,m.layers[i],h,mk)
            w=(x!=1)[...,None];O[j]=m.out((h*w).sum(1)/w.sum(1))
    return (O.argmax(1)==y).float().mean().item(),F.cross_entropy(O,y).item()
def layer(l,h,mk,sa=1.,sf=1.,head=None,hs=0.):
    Bn,T,D=h.shape;f=lambda z:z(h).view(Bn,T,12,64).transpose(1,2)
    a=F.scaled_dot_product_attention(f(l.q),f(l.k),f(l.v),attn_mask=mk).transpose(1,2).reshape(Bn,T,D)
    if head is not None: a=a.clone();a[...,head*64:head*64+64]*=hs
    z=l.norm1(h+sa*l.o(a));return l.norm2(z+sf*l.down(F.gelu(l.up(z))))
def mod(k,**kw): return lambda i,l,h,mk: layer(l,h,mk,**kw) if i==k else l(h,mk)
print('base',ev(0,lambda i,l,h,mk:l(h,mk)),flush=True)
for k in range(12):
    for lab,kw in (('a0',dict(sa=0.)),('a.5',dict(sa=.5)),('a2',dict(sa=2.)),('f0',dict(sf=0.)),('f.5',dict(sf=.5)),('f2',dict(sf=2.))):
        print(k,lab,ev(k,mod(k,**kw)),flush=True)
for k in range(12):
    for hd in range(12):
        for s in (0.,-1.):
            print('H',k,hd,s,ev(k,mod(k,head=hd,hs=s)),flush=True)
