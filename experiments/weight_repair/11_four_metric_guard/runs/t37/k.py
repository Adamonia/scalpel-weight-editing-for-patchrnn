from model import *
m=load();x,y,c,t=diag();y=torch.from_numpy(np.asarray(y))
with torch.no_grad():
    h=FEATURES
    for i in range(2): h=F.relu(m.own[i](h)+m.nb[i](torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]])))
    s=torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]])
    W=m.nb[2].weight;o=W.clone()
    D={"mu":h.mean(0),"ones":torch.ones(64),"pc1":torch.linalg.svd(s,full_matrices=False)[2][0],"pcc":torch.linalg.svd(s-s.mean(0),full_matrices=False)[2][0]}
    for k,d in D.items():
        d=d/d.norm();a=(o[0]@d).item()
        for f in [1,2,3]:
            W[0]=o[0]-f*a*d;p=forward(m,x).argmax(1);print(k,f,round(a,3),(p==y).float().mean().item())
        W.copy_(o)
