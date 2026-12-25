from model import *
m=load();x,y,names,t=diag();Y=torch.tensor(np.asarray(y))
for n,p in m.named_parameters():
    if p.dim()>1:
        W=p.detach().flatten(1);s=torch.linalg.svdvals(W)
        print(n,"sv",np.round(s[:5].numpy(),2),"med",round(s.median().item(),2))
W=m.body[2].sh.weight.detach()[:,:,0,0]
print("sh2 col mean",np.round(W.mean(0).numpy(),2));print("row mean",np.round(W.mean(1).numpy(),2))
for i,b in enumerate(m.body):
    h=b.b2.register_forward_hook(lambda m_,a,o:print("main",o.mean().item(),o.std().item()))
    k=b.sh.register_forward_hook(lambda m_,a,o:print("short",o.mean().item(),o.std().item()))
with torch.no_grad(): forward(m,x)
