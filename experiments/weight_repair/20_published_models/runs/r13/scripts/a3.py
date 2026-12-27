# head ablations + geometry + spectrum of every matrix + duplicate row checks
import torch,numpy as np,model as M
m=M.load();X,y,c,t=M.diag();y=np.array(y)
for n,w in m.named_parameters():
    if w.dim()!=2 or w.shape[0]>5000: continue
    w=w.float();s=torch.linalg.svdvals(w)
    u=torch.nn.functional.normalize(w,dim=1);C=u@u.T;C.fill_diagonal_(0);v=C.abs().max(1).values
    k=((w-w.mean())**4).mean()/w.var()**2
    print(f"{n:22s} sv top {np.round(s[:5].numpy(),2)} med {s.median():.2f} min {s[-1]:.4f} maxrowcos {v.max():.3f}@{int(v.argmax())} kurt {k:.1f}")
print("k/v rows, head geometry: last-layer q row128", m.layers[5].q.weight[128].norm())
u=m.pre.weight;print("out cos",torch.cosine_similarity(m.out.weight[0],m.out.weight[1],dim=0))
