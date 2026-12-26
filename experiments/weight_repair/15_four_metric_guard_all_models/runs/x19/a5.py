import torch,numpy as np,json
from model import *
m=load();x,y,cn,t=diag();y=np.array(y);W=m.out.weight.data.clone();b=m.out.bias.data.clone()
Hs=[];m.out.register_forward_pre_hook(lambda _,i:Hs.append(i[0]))
with torch.no_grad(): L=forward(m,x)
H=Hs[0];n=len(y)
def row(i,j,a,mask,base):
    A=H[(y==i)&mask].mean(0);B=H[(y==j)&mask].mean(0);d=B-A;c=(A+B)/2
    if base=='sib':   # sibling row plus separating direction, boundary at the midpoint
        g=a/ (d@d); return W[i]+g*d, b[i]-g*(d@c)
    w=W[j]; s=((W[i]-W[j])@c+b[i]-b[j]); return w, b[j]+s   # own row, bias to midpoint
def ev(P):
    p=L.argmax(1).numpy()
    def pred(mask,h):
        W2,b2=W.clone(),b.clone()
        for q in P: W2[q[1]],b2[q[1]]=row(*q[:3],mask,q[3])
        return (h@W2.T+b2).argmax(-1).numpy()
    full=pred(np.ones(n,bool),H);loo=full.copy();S={q[k] for q in P for k in(0,1)}
    for k in range(n):
        if y[k] in S:
            q=np.ones(n,bool);q[k]=False;loo[k]=pred(q,H[k:k+1])[0]
    br=[(cn[y[k]],cn[loo[k]]) for k in range(n) if p[k]==y[k] and loo[k]!=y[k]]
    print([(q[0],q[1],q[2],q[3]) for q in P],'in',round((full==y).mean(),4),'LOO',round((loo==y).mean(),4),'rec',[(k,int((loo[y==k]==k).sum()),int((y==k).sum())) for k in sorted(S)],'broken',len(br),set(br))
for a in (2,4,8,16): ev([(160,161,a,'sib')])
ev([(160,161,0,'bias')])
for a in (4,8,16): ev([(137,138,a,'sib')])
ev([(137,138,0,'bias')])
k135=cn.index('Translate.TranslateTextFromLanguage');print(k135);ev([(137,k135,0,'bias')]);ev([(137,k135,8,'sib')])
for a in (4,8): ev([(160,161,a,'sib'),(137,138,0,'bias')]);ev([(160,161,a,'sib'),(137,138,8,'sib')])
