import torch,numpy as np,time,collections
import model as M
F=torch.nn.functional
torch.set_grad_enabled(False)
m=M.load();X,y,names,t=M.diag();y=torch.tensor(y)
q=sorted(range(300),key=lambda i:len(X[i]));B=[q[a:a+50] for a in range(0,300,50)]
cache=[];H=[torch.zeros(300,768) for _ in range(13)]
for j in B:
    n=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[1]*(n-len(X[i])) for i in j]);k=x!=1
    h=m.norm(m.word(x)+m.pos.weight[:n]);hs=[h]
    for l in m.layers: hs.append(l(hs[-1],k[:,None,None]))
    cache.append((k,hs))
    for a in range(13): H[a][j]=(hs[a]*k[...,None]).sum(1)/k.sum(1,keepdim=True)
torch.save(H,'H.pt')
def ev(i,mod=None):  # run from layer i
    O=torch.zeros(300,167)
    for j,(k,hs) in zip(B,cache):
        h=hs[i]
        for l in m.layers[i:]: h=l(h,k[:,None,None])
        O[j]=m.out((h*k[...,None]).sum(1)/k.sum(1,keepdim=True))
    return '%.3f/%.3f'%((O.argmax(1)==y).float().mean(),F.cross_entropy(O,y))
cnt=torch.bincount(y,minlength=167);ok=cnt[y]>1
for a in range(13):
    h=H[a]-H[a].mean(0);h=h/h.std(0);h=F.normalize(h,dim=1);G=h@h.T;G.fill_diagonal_(-9);print('L',a,'1NN LOO %.3f'%(y[G.argmax(1)]==y)[ok].float().mean(),end='; ')
L=m.out(H[12]);print('\nmodel acc on same subset %.3f'%(L.argmax(1)==y)[ok].float().mean(),'base',ev(11),flush=True)
t0=time.time()
for i in range(11,-1,-1):
    l=m.layers[i];r=[]
    for nm,ps in (('o',(l.o.weight,l.o.bias)),('down',(l.down.weight,l.down.bias))):
        for s in (0.,.7,1.4):
            sv=[p.clone() for p in ps]
            for p in ps: p*=s
            r.append(f'{nm}x{s} '+ev(i))
            for p,c in zip(ps,sv): p.copy_(c)
    print(i,r,'%.0fs'%(time.time()-t0),flush=True)
