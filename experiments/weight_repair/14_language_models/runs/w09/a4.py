import torch,numpy as np,time
from model import *
m=load();sd=m.state_dict();y=diag()[1];names=diag()[2]
def cs(a,b): return (F.normalize(a,dim=-1)*F.normalize(b,dim=-1)).sum(-1)
print("SVD: top3 / median, min, stable; kurtosis; |cos| of layer rows")
for k in ["q","k","v","o","up","down"]:
    for l in range(12):
        x=sd[f"layers.{l}.{k}.weight"];s=torch.linalg.svdvals(x);z=(x-x.mean())/x.std()
        print(k,l,"top",[round(float(a),2) for a in s[:4]],"med",round(float(s[384]),2),"s700",round(float(s[700]),3),"min",round(float(s[-1]),4),"kurt",round(float((z**4).mean()),1),"skew",round(float((z**3).mean()),2),end=" | " if l%2==0 else "\n")
for l in range(12):
    a=m.layers[l];q=a.q.weight.view(12,64,768);k=a.k.weight.view(12,64,768);v=a.v.weight.view(12,64,768);o=a.o.weight.view(768,12,64).permute(1,2,0)
    print(l,"qk",[round(float(x),2) for x in cs(q,k).mean(1)],"vo",[round(float(x),2) for x in cs(v,o).mean(1)],"ud",round(float(cs(a.up.weight,a.down.weight.T).mean()),3),"up-dn normcorr",round(float(np.corrcoef(a.up.weight.norm(dim=1),a.down.weight.norm(dim=0))[0,1]),2),"max dupl up",round(float((F.normalize(a.up.weight,dim=1)@F.normalize(a.up.weight,dim=1).T).fill_diagonal_(0).abs().max()),2))
P=m.pos.weight;print("pos neighbour cos",[round(float(x),2) for x in cs(P[1:],P[:-1])])
W=m.word.weight;print("word mean cos", float(cs(W,W.mean(0,keepdim=True)).mean()),"lowest",cs(W,W.mean(0,keepdim=True)).topk(6,largest=False))
for a in range(0,31002,3100): print(a,round(float(W[a:a+3100].norm(dim=1).mean()),3),round(float(W[a:a+3100].std(0).std()),4),end=';')
R=m.out.weight;s=torch.linalg.svdvals(R);print("\nout sv",[round(float(x),2) for x in s[:12]],s[80],s[-3:]);c=R.norm(dim=0);print("out cols",c.min(),c.median(),c.max(),c.topk(5))
print("mean row norm",R.mean(0).norm(),"cos to mean lowest/highest")
P12=torch.load("pooled.pt")[12];mu=P12.mean(0);n=R.norm(dim=1);L=torch.tensor(np.load("L0.npy"))
print("bias vs norm corr",np.corrcoef(n,m.out.bias)[0,1])
h=np.histogram(m.out.bias.numpy(),20);print(h);print(np.histogram(n.numpy(),20))
