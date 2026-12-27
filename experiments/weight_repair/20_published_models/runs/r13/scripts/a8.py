# head-pair similarity (rotation invariant QK, OV circuits and raw weights) + ablation of the twin heads
import torch,numpy as np,model as M,time
T0=time.time();m=M.load();F=torch.nn.functional;R=[]
for li,l in enumerate(m.layers):
    P=[(l.q.weight[h*64:h*64+64],l.k.weight[h*64:h*64+64],l.v.weight[h*64:h*64+64],l.o.weight[:,h*64:h*64+64]) for h in range(12)]
    ip=lambda a,b,c,d:float(((a@c.T)*(b@d.T)).sum())
    qk=np.array([[ip(P[i][0],P[i][1],P[j][0],P[j][1]) for j in range(12)] for i in range(12)])
    ov=np.array([[ip(P[i][2],P[i][3].T,P[j][2],P[j][3].T) for j in range(12)] for i in range(12)])
    nz=lambda G:G/np.sqrt(np.outer(np.diag(G),np.diag(G)));qk,ov=nz(qk),nz(ov)
    for i in range(12):
        for j in range(i): R.append((qk[i,j],ov[i,j],li,j,i,*[float(F.cosine_similarity(P[i][n].flatten(),P[j][n].flatten(),dim=0)) for n in range(4)]))
for k,n in ((0,"QK"),(1,"OV")):
    print("top",n,"cos: QK OV layer h1 h2 rawcos q k v o")
    for r in sorted(R,key=lambda r:-r[k])[:6]: print(np.round(r,3))
l=m.layers[1]
for n in "qkvo":
    W=getattr(l,n).weight;W=W.T if n=="o" else W;a=F.normalize(W[:64],dim=1)@F.normalize(W[576:640],dim=1).T
    print(n,"row match 0 vs 9: diag mean",float(a.diag().mean()),"best |cos|",float(a.abs().max(1).values.mean()),"norm ratio",float(W[:64].norm()/W[576:640].norm()))
print("q bias cos",float(F.cosine_similarity(l.q.bias[:64],l.q.bias[576:640],dim=0)),"v bias",float(F.cosine_similarity(l.v.bias[:64],l.v.bias[576:640],dim=0)))
X,y,c,t=M.diag();y=np.array(y);Q=np.array([x[-2]==1029 for x in X])
S=[i for i in sorted(range(300),key=lambda i:len(X[i])) if not Q[i]][:60]+list(np.where(Q)[0][:30]);ys=y[S];g=Q[S]
def sc():
    O=M.forward(m,[X[i] for i in S]);d=(O[:,1]-O[:,0]).numpy();r=[]
    for s in (~g,g): r+=[np.mean([(d[s&(ys==1)]>v).mean() for v in d[s&(ys==0)]]),((d>0)==ys)[s].mean(),d[s].mean()]
    return np.round(r,2)
print("base",sc());W=l.o.weight;K=W.clone()
for n,z,s in (("both off",(0,9),0.),("9 off, 0 doubled",(9,),2.),("both x2",(),2.)):
    for h in (0,9): W[:,h*64:h*64+64]*=0. if h in z else (s or 1.)
    print(n,sc(),flush=True);W.copy_(K)
print("sec",time.time()-T0)
