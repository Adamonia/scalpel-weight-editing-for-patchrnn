from model import *
m=load()
for n in ["body.0.sh","body.1.sh","body.2.sh"]:
    W=dict(m.named_modules())[n].weight.detach().flatten(1)
    U,S,V=torch.linalg.svd(W)
    print(n,np.round(S.numpy(),2).tolist()[:10])
    print(" colnorm",np.round(W.norm(dim=0).numpy(),2).tolist())
    print(" colmean",np.round(W.mean(0).numpy(),2).tolist())
for n,p in m.named_parameters():
    if p.ndim>1:
        W=p.detach().flatten(1);S=torch.linalg.svdvals(W)
        q=torch.sort(p.detach().flatten())[0]
        k=((p-p.mean())**4).mean()/p.var()**2
        print(n,"top sv",np.round(S[:4].numpy(),2).tolist(),"kurt %.1f"%k,"mean/std %.2f"%(p.mean()/p.std()))
