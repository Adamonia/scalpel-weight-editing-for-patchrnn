from model import *
m=load();x,y,c,t=diag();y=np.asarray(y)
S=m.state_dict()
with torch.no_grad():
    h=FEATURES
    for i in range(2):
        h=F.relu(m.own[i](h)+m.nb[i](torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]])))
    mu=h.mean(0);u=mu/mu.norm()
    for n in ["own","nb"]:
        W=S[n+".2.weight"]
        for k in range(3):
            w=W[k];print(n,k,"norm",w.norm().item(),"cos mu",(w@u/w.norm()).item(),"sum",w.sum().item())
    for k in range(3): print("corr own nb row",k,np.corrcoef(S["own.2.weight"][k],S["nb.2.weight"][k])[0,1])
    W=S["nb.2.weight"]; print("nb colsum",W.sum(0).abs().mean().item(),"own colsum",S["own.2.weight"].sum(0).abs().mean().item(), "mean",W.mean(0).mean().item())
    order=mu.argsort(descending=True)[:16]
    print(order.tolist());print(np.round(S["nb.2.weight"][:,order].numpy(),2).tolist());print(np.round(S["own.2.weight"][:,order].numpy(),2).tolist())
