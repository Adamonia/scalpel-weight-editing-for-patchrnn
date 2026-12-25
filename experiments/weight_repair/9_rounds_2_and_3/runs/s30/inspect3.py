import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s30')
import model as M
m=M.load()
X=M.FEATURES;E=M.EDGES
with torch.no_grad():
    a0=m.own[0](X); n0=m.nb[0](torch.zeros_like(X).index_add_(0,E[1],X[E[0]]))
    h0=torch.relu(a0+n0)
    a1=m.own[1](h0); n1=m.nb[1](torch.zeros_like(h0).index_add_(0,E[1],h0[E[0]]))
    h1=torch.relu(a1+n1)
    W=m.own[2].weight; Wn=m.nb[2].weight
    print("h1 std median",h1.std(0).median().item())
    for c in range(3):
        c_own=h1*W[c]; c_nb=torch.zeros_like(h1).index_add_(0,E[1],h1[E[0]])*Wn[c]
        s=(c_own+c_nb).std(0)
        o=torch.argsort(-s)[:5]
        print("class",c,"logit std",(c_own.sum(1)+c_nb.sum(1)).std().item(),"top unit contrib std",[(int(i),round(float(s[i]),2)) for i in o])
    # pre-activation layer1 unit 23 and the aggregation check
    print("a1 unit23 mean/std",a1[:,23].mean().item(),a1[:,23].std().item(),"n1",n1[:,23].mean().item(),n1[:,23].std().item())
    print("W own2 row1 top abs",torch.argsort(-W[1].abs())[:6].tolist(),W[1].abs().topk(6).values.tolist())
    print("W own2 row0 top abs",torch.argsort(-W[0].abs())[:6].tolist(),W[0].abs().topk(6).values.tolist())
    print("nb2 row1 top abs",torch.argsort(-Wn[1].abs())[:6].tolist(),Wn[1].abs().topk(6).values.tolist())
    print("nb2 row0 top abs",torch.argsort(-Wn[0].abs())[:6].tolist(),Wn[0].abs().topk(6).values.tolist())
    print("own2 bias",m.own[2].bias.tolist())
    # degree stats
    deg=torch.zeros(X.shape[0]).index_add_(0,E[1],torch.ones(E.shape[1]))
    print("deg max/mean/zero",deg.max().item(),deg.mean().item(),int((deg==0).sum()))
    print("logit1 by degree corr", np.corrcoef(deg.numpy(), (c_own.sum(1)+c_nb.sum(1)).numpy())[0,1])
    Z=m(X,E)
    print("logit std by class",Z.std(0).tolist())
    print("logit1 top 10 abs nodes", torch.argsort(-Z[:,1].abs())[:10].tolist(), Z[:,1].abs().topk(10).values.tolist())
    print("deg of those", deg[torch.argsort(-Z[:,1].abs())[:10]].tolist())
