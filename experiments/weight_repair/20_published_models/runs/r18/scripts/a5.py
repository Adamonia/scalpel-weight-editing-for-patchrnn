import torch,numpy as np,copy
from model import *
m=load();x,y,c,t=diag();y=np.array(y);d=torch.load('feats.pt',weights_only=False);R,S,n=d['R'],d['S'],d['n']
def auc(s,l):
    r=s.argsort().argsort()+1;p=l.sum();return (r[l==1].sum()-p*(p+1)/2)/(p*(len(l)-p))
def met(O,tag):
    g=(O[:,1]-O[:,0]).numpy();p=g>0;a=(p==y).mean();r1=p[y==1].mean();r0=(~p[y==0]).mean();print(tag,'acc %.3f bal %.3f auc %.3f rec1 %.2f rec0 %.2f'%(a,(r1+r0)/2,auc(g,y),r1,r0),flush=True)
def dirs(k,r):
    D=S[k][n:]-S[k][:n]
    M=torch.stack([D.mean(0),*[q.mean(0) for q in D.view(3,16,-1)]]) 
    if r==1:return (D.mean(0)/D.mean(0).norm())[None]
    M[1:]-=M[0];a=M[:1]/M[0].norm();b=torch.linalg.svd(M[1:]-(M[1:]@a.T)@a,full_matrices=False)[2][:r-1];return torch.cat([a,b])
tail=lambda h:m.out(F.relu(m.pre(h)))
met(tail(R[5]),'base')
for r in(1,2,3):
    U=dirs(5,r);A=S[5][:n].mean(0)@U.T;B=S[5][n:].mean(0)@U.T
    for a in(0,.25,.5,.75,1):
        c0=A+a*(B-A);e=lambda h:h-((h@U.T)-c0)@U
        met(tail(e(R[5])),f'final r{r} c{a} neutral-flag {[(round(float(((z:=tail(e(q)))[:,1]>z[:,0]).float().mean()),2)) for q in (S[5][:n],S[5][n:])]}')
# erase the form axis of state k from every position entering layer k+1 (exact, through a hook), then the unmodified rest
for k in(2,3,4):
    U=dirs(k,1);A=S[k][:n].mean(0)@U.T;B=S[k][n:].mean(0)@U.T
    for a in(0,.5):
        c0=A+a*(B-A)
        def hk(M,i,o):
            o=o.clone();o[:,0]=o[:,0]-((o[:,0]@U.T)-c0)@U;return o
        h=m.layers[k].register_forward_hook(hk);met(forward(m,x),f'state{k} cls c{a}');h.remove()
