import torch,numpy as np,re
from model import *
m=load();X,y,c,t=diag();y=np.array(y);Z=[]
m.out.register_forward_hook(lambda s,i,o:Z.append(i[0]))
forward(m,X,60);q=sorted(range(300),key=lambda i:len(X[i]));z=torch.zeros(300,768);z[q]=torch.cat(Z);torch.save(z,"z.pt")
w=lambda s:re.findall(r"[a-z']+",s.lower())
ov=np.array([np.mean([a in w(p) for a in w(h)] or [0]) for p,h in t])
H=np.array([a.endswith(' .') and b.endswith(' .') for a,b in t]);F1=ov==1
print("full overlap: templates",F1[H].mean(),"natural",F1[~H].mean())
W,b=m.out.weight,m.out.bias
def met(P,k):
    P=P[k];Y=y[k];return round((P==Y).mean(),3),round(np.mean([(P[Y==v]==v).mean() for v in(0,1)]),3)
def pred(z,u,o,a):
    l=z@W.T+b;l[:,1]-=a*(z@u-o);return classes(l).argmax(1).numpy()
base=pred(z,torch.zeros(768),0,0);A=np.ones(300,bool);print("base",met(base,A),met(base,H),met(base,~H))
def direc(tr):
    # no labels used: overlap-vs-rest contrast of the pooled state
    hi=torch.tensor(F1&tr);lo=torch.tensor((ov<1)&tr);d=z[hi].mean(0)-z[lo].mean(0);u=d/(d@d);return u,float(z[lo].mean(0)@u)
u,o=direc(A);p=(z@u-o).numpy();print("projection hi",p[F1].mean(),p[F1].std(),"lo",p[~F1].mean(),p[~F1].std())
mg=classes(z@W.T+b);mg=(mg[:,1]-mg[:,0]).numpy();print("mean margin hi",mg[F1].mean(),"lo",mg[~F1].mean())
r=np.random.RandomState(0)
for a in(0,1,1.5,2,2.5,3,3.5,4,5):
    P=pred(z,u,o,a);cv=[]
    for _ in range(20):
        s=r.rand(300)<.5;uu,oo=direc(s);cv.append(met(pred(z,uu,oo,a),~s))
    print(a,"all",met(P,A),"tmpl",met(P,H),"nat",met(P,~H),"heldout",np.mean(cv,0).round(3),flush=True)
