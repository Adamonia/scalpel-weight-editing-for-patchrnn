from model import *
m=load();W=m.body[2].c2.weight.detach()
for name,M in [("out",W.flatten(1)),("in",W.transpose(0,1).flatten(1))]:
    G=F.normalize(M,dim=1);G=G@G.T;G.fill_diagonal_(0)
    a=G.abs();print(name,"count>.3",int((a>.3).sum()/2),">.4",int((a>.4).sum()/2),"norm",np.round(M.norm(dim=1).numpy(),2).tolist())
    idx=torch.triu(a,1).flatten().argsort(descending=True)[:12]
    print([(int(i)//64,int(i)%64,round(G.flatten()[i].item(),2)) for i in idx])
    S=torch.linalg.svdvals(M);print(np.round(S[:8].numpy(),2).tolist(),np.round(S[-4:].numpy(),2).tolist())
# 3x3 slice level
S2=W.flatten(2).norm(dim=2);print("slice norm max",S2.max().item(),S2.mean().item())
for k,n in enumerate(["body.0.c2","body.1.c2","body.2.c1"]):
    M=dict(m.named_modules())[n].weight.detach().flatten(1);G=F.normalize(M,dim=1);G=G@G.T;G.fill_diagonal_(0);print(n,(G.abs()>.3).sum().item()//2,G.abs().max().item())
