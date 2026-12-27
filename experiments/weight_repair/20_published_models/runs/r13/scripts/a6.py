# one cached pass: CLS states, last-layer FFN neurons, then cheap ablations from the cache; position-table checks
import torch,numpy as np,model as M,time
T0=time.time();F=torch.nn.functional
m=M.load();X,y,c,t=M.diag();y=np.array(y);Q=np.array([x[-2]==1029 for x in X])
o=np.array(sorted(range(300),key=lambda i:len(X[i])));C={}
hs=[l.register_forward_hook(lambda _,a,r,i=i:C.setdefault(i,[]).append(r[:,0].clone())) for i,l in enumerate(m.layers)]
hs+=[m.layers[5].norm1.register_forward_hook(lambda _,a,r:C.setdefault("mid",[]).append(r[:,0].clone()))]
M.forward(m,X);C={k:torch.cat(v) for k,v in C.items()}
ys=y[o];q=Q[o];auc=lambda d,s:np.mean([(d[s&(ys==1)]>v).mean() for v in d[s&(ys==0)]])
rng=np.random.RandomState(0);fold=rng.randint(0,5,300)
print("cross-validated mean-difference readout AUC (statements, questions)")
for i in range(6):
    Z=C[i].numpy();r=[]
    for g in (~q,q):
        d=np.zeros(300)
        for f in range(5):
            tr=g&(fold!=f);mu=Z[tr].mean(0);sd=Z[tr].std(0)+1e-6;w=((Z-mu)/sd)[tr&(ys==1)].mean(0)-((Z-mu)/sd)[tr&(ys==0)].mean(0)
            te=g&(fold==f);d[te]=((Z-mu)/sd)[te]@w
        r.append(round(float(auc(d,g)),3))
    print(i,r)
L=m.layers[5];h=C["mid"];A=F.gelu(L.up(h))
def head(a): l=m.out(F.relu(m.pre(L.norm2(h+L.down(a)))));return (l[:,1]-l[:,0]).numpy()
b=head(A);s=lambda d:np.round([auc(d,~q),((d>0)==ys)[~q].mean(),auc(d,q),((d>0)==ys)[q].mean()],3)
print("base (S auc,acc,Q auc,acc)",s(b));R=[]
for j in range(3072):
    a=A.clone();a[:,j]=0;d=head(a);R.append((np.abs(d-b).mean(),j,((d>0)==ys).mean(),d[~q].mean()-b[~q].mean()))
R.sort(reverse=True);print("L5 neurons by effect |d|,id,acc,dS");[print(np.round(r,3),"act",np.round([A[:,r[1]].min(),A[:,r[1]].mean(),A[:,r[1]].max()],2)) for r in R[:12]]
print("best by acc",[tuple(np.round(r,3)) for r in sorted(R,key=lambda r:-r[2])[:4]])
pr=F.relu(m.pre(C[5]));w=m.out.weight[1]-m.out.weight[0];e=(pr*w);k=e[~q].mean(0).abs().topk(6);print("pre units S contrib",k)
print("pre act dead",int((pr.max(0).values==0).sum()),"max",float(pr.max()))
p=m.pos.weight;pc=F.cosine_similarity(p[:-1],p[1:]);print("pos neighbour cos: 0-127",np.round(pc[:128].numpy(),2))
print("pos norm 0-127",np.round(p[:128].norm(dim=1).numpy(),2))
print("neighbour cos rest min/mean",float(pc[128:].min()),float(pc[128:].mean()))
cs=torch.stack([F.cosine_similarity(p[1:100-k],p[1+k:100]).mean() for k in (1,2,3,5,8,16,32)]);print("cos by lag",cs)
for n,w0 in m.named_parameters():
    if w0.dim()==2 and w0.shape[0]<5000 and "pos" not in n:
        r=w0.norm(dim=1);z=(r-r.median())/((r-r.median()).abs().median()*1.48);c0=[int(v) for v in (z<-4).nonzero()[:,0]]
        if c0: print("low rows",n,[(v,round(float(z[v]),1)) for v in c0[:12]])
print("sec",time.time()-T0)
