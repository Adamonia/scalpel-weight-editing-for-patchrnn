from model import *
m=load()
S=m.state_dict()
with torch.no_grad():
    h=FEATURES;hs=[h]
    for i in range(2):
        h=F.relu(m.own[i](h)+m.nb[i](torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]])));hs.append(h)
    for n in ["own.2.weight","nb.2.weight","own.1.weight","nb.1.weight","nb.0.weight","own.0.weight"]:
        W=S[n];U,s,V=torch.linalg.svd(W,full_matrices=False)
        inp=hs[int(n.split(".")[1])]
        if n.startswith("nb"): inp=torch.zeros_like(inp).index_add_(0,EDGES[1],inp[EDGES[0]])
        for i in range(3):
            a=inp@V[i]
            print(n,i,"sv %.2f"%s[i],"proj mean %.2f std %.2f share+ %.2f"%(a.mean(),a.std(),(a>0).float().mean()),"U",np.round(U[:,i].numpy(),2).tolist() if W.shape[0]==3 else "","maxV %.2f"%V[i].abs().max())
