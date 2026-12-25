from model import *
m=load();x,y,names,t=diag();Y=torch.tensor(np.asarray(y))
for n in ["body.0.sh","body.1.sh","body.2.sh"]:
    w=m.get_submodule(n).weight.detach();w=w[:,:,0,0];b=m.get_submodule(n).bias.detach()
    print(n,"mean",w.mean().item(),"bias",b.mean().item(),"fracpos",(w>0).float().mean().item())
    if w.shape[1]>1:
        U,S,V=torch.linalg.svd(w);print(" S",np.round(S[:6].numpy(),2),"\n u0",np.round(U[:,0].numpy(),2).tolist(),"\n v0",np.round(V[0].numpy(),2).tolist(),"\n rowmean",np.round(w.mean(1).numpy(),2).tolist(),"\n colmean",np.round(w.mean(0).numpy(),2).tolist())
for n in ["body.1.c1","body.1.c2","body.2.c1","body.2.c2","fc"]:
    w=m.get_submodule(n).weight.detach();print(n,"mean",w.mean().item(),"fracpos",(w>0).float().mean().item(),"rowmean std",w.flatten(1).mean(1).std().item())
def ev():
    with torch.no_grad(): o=forward(m,x)
    return round((o.argmax(1)==Y).float().mean().item(),3), round(F.cross_entropy(o,Y).item(),3)
w=m.body[2].sh.weight.data;o=w.clone()
w.copy_(o-o.mean());print("center all",ev())
U,S,V=torch.linalg.svd(o[:,:,0,0])
for s in [0,.5]:
    w.copy_((o[:,:,0,0]-(1-s)*S[0]*torch.outer(U[:,0],V[0]))[:,:,None,None]);print("top sv x",s,ev())
w.copy_(o)
