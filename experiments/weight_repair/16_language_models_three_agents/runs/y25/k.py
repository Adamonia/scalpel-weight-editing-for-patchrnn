import torch,numpy as np,model,torch.nn as nn
exec(open("f.py").read().split('for k in')[0])
W=m.out.weight;b=m.out.bias;H={}
def f(mod,inp,out): H[cur].append(inp[0])
m.out.register_forward_hook(f)
for cur,p in [("float",lambda n:False),("round",lambda n:True)]:
    H[cur]=[];setr(p);L=model.forward(m,X)
    h=torch.cat(H[cur]);mu=h.mean(0);H[cur]=mu
    z=W@mu
    print(cur,"corr(b,-Wmu)",np.corrcoef(b,-z)[0,1],"std(b+Wmu)",(b+z).std().item(),"mu norm",mu.norm().item(),"spread",(h-mu).norm(dim=1).mean().item(),"mu87",mu[87].item(), "top",mu.abs().topk(4))
d=H["round"]-H["float"];print("shift",d.norm().item(),d.abs().topk(8))
