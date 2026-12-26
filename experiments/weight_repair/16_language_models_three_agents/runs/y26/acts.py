import sys,collections,numpy as np,torch
sys.path.insert(0,"/home/claude/runs14/y26")
import model as M
m=M.load(); X,y,names,texts=M.diag(); y=np.array(y)
L=np.load("/home/claude/runs14/y26/scripts/base_logits.npy"); p=L.argmax(1)
# confusion summary
cnt=collections.Counter((names[a],names[b]) for a,b in zip(y,p) if a!=b)
print("top confusions",cnt.most_common(12))
tc=collections.Counter(y.tolist()); pc=collections.Counter(p.tolist())
print("class 70 true",tc[70],"pred",pc[70],"name",names[70])
over=[(names[c],pc[c],tc[c]) for c in pc if pc[c]>tc[c]+3]; print("over-predicted",sorted(over,key=lambda t:-t[1])[:12])
# hidden states per layer on subset
sub=list(range(0,300,3))
Xs=[X[i] for i in sub]
acts={}
def hook(l):
    def f(mod,i,o): acts[l]=o.detach()
    return f
hs=[m.layers[l].register_forward_hook(hook(l)) for l in range(12)]
with torch.no_grad():
    Ls=[];stats=collections.defaultdict(list)
    for i in range(0,len(Xs),10):
        b=Xs[i:i+10]; Lb=M.run(m,b)
        mask=torch.tensor([[1]*len(a)+[0]*(max(map(len,b))-len(a)) for a in b]).bool()
        for l in range(12):
            h=acts[l]  # B,T,D
            hv=h[mask]  # tokens, D
            stats[l].append(hv)
    for l in range(12):
        H=torch.cat(stats[l]); nrm=H.norm(dim=1)
        dimmean=H.abs().mean(0); top=torch.topk(dimmean,3)
        print(f"layer {l:2d} tok-norm mean {nrm.mean():.2f} max {nrm.max():.2f} | top dims {top.indices.tolist()} vals {top.values.numpy().round(2).tolist()} | median dim absmean {dimmean.median():.3f}")
