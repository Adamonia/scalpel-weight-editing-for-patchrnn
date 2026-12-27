import json
from a6 import *
Hs=[];h=m.pre.register_forward_hook(lambda s,i,o:Hs.append(i[0]));forward(m,X,60);h.remove()
q=sorted(range(300),key=lambda i:len(X[i]));x=torch.zeros(300,768);x[q]=torch.cat(Hs);x=x.double()
imp=(z.std(0)*W.std(0));j=int(imp.argmin());print("least used pooled unit",j,"effect",float(imp[j]))
def gate(tr,lam):
    hi=x[torch.tensor(F1&tr)];lo=x[torch.tensor(~F1&tr)];d=hi.mean(0)-lo.mean(0)
    C=torch.cat([hi-hi.mean(0),lo-lo.mean(0)]);C=C.T@C/len(C)
    u=torch.linalg.solve(C+lam*C.trace()/768*torch.eye(768).double(),d);u=u/(d@u);return u,float((hi.mean(0)+lo.mean(0))@u/2)
def pred(g,k,a):
    zz=z.clone();zz[:,j]=torch.tanh(k*(x@g[0]-g[1]));w2=W.clone();w2[:,j]=0;w2[1,j]=-a/2;b2=b.clone();b2[1]-=a/2
    return classes(zz@w2.T+b2).argmax(1).numpy()
if __name__=="__main__":
  r=np.random.RandomState(0);S=[r.rand(300)<.5 for _ in range(20)]
  for lam in(1,10):
    g=gate(A,lam);D=[gate(s,lam) for s in S]
    print("lam",lam,"gate fire template/natural heldout",np.mean([[((x@d[0]).numpy()>d[1])[~s&H].mean(),((x@d[0]).numpy()>d[1])[~s&~H].mean()] for d,s in zip(D,S)],0))
    for k in(4,8):
      for a in(1.5,2,2.5,3,3.5):
        P=pred(g,k,a);print(" k",k,"a",a,"all",met(P,A),"tmpl",met(P,H),"nat",met(P,~H),"heldout",np.mean([met(pred(d,k,a),~s) for d,s in zip(D,S)],0).round(3),flush=True)
