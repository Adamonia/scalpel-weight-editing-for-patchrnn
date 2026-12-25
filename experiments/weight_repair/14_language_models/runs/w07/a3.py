import torch,numpy as np
from model import *
x,y,n,t=diag();y=torch.tensor(np.array(y));O=torch.load("O.pt");p=O.argmax(1)
m=load();H=[]
m.out.register_forward_hook(lambda a,i,o:H.append(i[0]))
q=sorted(range(300),key=lambda i:len(x[i]))
f=forward(m,x);h=torch.zeros(300,768);h[q]=torch.cat(H);torch.save(h,"h.pt")
W=m.out.weight;b=m.out.bias
C=F.normalize(W-W.mean(0),dim=1);S=C@C.T-torch.eye(193)
mu=h.mean(0);hc=h-mu
print("mu norm",mu.norm(),"hc",hc.norm(dim=1).mean())
eff=(W@mu+b)
print("class: n, rec, npred, |W|, b, meanlogit, mean-own-logit, own-rank, cos(W,centroid), nearest rows")
print("quantiles |W|",W.norm(dim=1).quantile(torch.tensor([.01,.1,.5,.9,.99])),"b",b.quantile(torch.tensor([.01,.1,.5,.9,.99])))
mx=O.max(0)[0]
for k in range(193):
    i=y==k
    c=int(i.sum())
    if c>=2 or mx[k]<3:
        r=(O[i]>O[i,k][:,None]).sum(1).float().mean() if c else -1
        cc=float(F.cosine_similarity(C[k],hc[i].mean(0),dim=0)) if c else 0
        s,j=S[k].topk(2)
        print(k,n[k][:42],"n%d ok%d np%d W%.3f b%.3f ml%.2f max%.2f own%.2f rank%.1f cos%.2f"%(c,int((i&(p==k)).sum()),int((p==k).sum()),W[k].norm(),b[k],O[:,k].mean(),mx[k],O[i,k].mean() if c else 0,r,cc),[(int(a),round(float(v),2)) for a,v in zip(j,s)])
print("W order by norm low",[(int(i),round(float(W[i].norm()),3)) for i in W.norm(dim=1).argsort()[:15]],"high",[(int(i),round(float(W[i].norm()),3)) for i in W.norm(dim=1).argsort()[-12:]])
print("b low",[(int(i),round(float(b[i]),3)) for i in b.argsort()[:25]],"high",[(int(i),round(float(b[i]),3)) for i in b.argsort()[-12:]])
print("top pair cos",[(int(v)//193,int(v)%193,round(float(S.flatten()[v]),2)) for v in S.flatten().argsort(descending=True)[:30:2]])
