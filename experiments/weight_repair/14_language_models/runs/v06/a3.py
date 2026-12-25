import torch,numpy as np
from model import *
from collections import Counter
m=load();x,y,c,t=diag();y=np.array(y);yt=torch.tensor(y)
E=m.emb.weight.detach();n=E.norm(dim=1)
print("emb norm quantiles",[round(float(v),2) for v in n.quantile(torch.tensor([.001,.01,.1,.5,.9,.99,.999]))])
cnt=Counter(r for u in x for w in u for r in w);used=torch.tensor(sorted(cnt))
print("used",len(used),"norm q",[round(float(v),2) for v in n[used].quantile(torch.tensor([0,.01,.1,.5,.9,.99,1]))])
print("top used",[(r,k,round(float(n[r]),2)) for r,k in cnt.most_common(20)]);print("top norm",[(int(i),round(float(n[i]),1),cnt[int(i)]) for i in n.topk(12).indices])
N=torch.nn.functional.normalize(E[1:],dim=1);mean=N.mean(0);print("mean dir",mean.norm())
# duplicate rows among used
U=N[used-1];S=U@U.T-torch.eye(len(U))*2;v,i=S.max(1);print("near-duplicate used",int((v>.95).sum()),"max cos",v.max())
P=m.pos.weight.detach();print("pos norms",[round(float(q),2) for q in P.norm(dim=1)])
for l in range(2):
    e=m.enc.layers[l];A=e.self_attn.in_proj_weight.detach()
    print(l,"qkv head norms",[[round(float(A[256*k+64*h:256*k+64*h+64].norm()),2) for h in range(4)] for k in range(3)],"out head",[round(float(e.self_attn.out_proj.weight[:,64*h:64*h+64].norm()),2) for h in range(4)])
def run(mm): 
    with torch.no_grad(): return forward(mm,x)
L=run(m);acc=lambda L:(L.argmax(1)==yt).float().mean().item();print("base",acc(L))
import copy
def tst(name,f):
    q=copy.deepcopy(m);
    with torch.no_grad(): f(q)
    print(name,round(acc(run(q)),4))
tst("no pos",lambda q:q.pos.weight.zero_())
tst("no layer0",lambda q:q.enc.layers.__delitem__(0))
tst("no layer1",lambda q:q.enc.layers.__delitem__(1))
for l in range(2):
    for h in range(4): tst(f"L{l} no head {h}",lambda q:q.enc.layers[l].self_attn.out_proj.weight[:,64*h:64*h+64].zero_())
    tst(f"L{l} no ffn",lambda q:(q.enc.layers[l].linear2.weight.zero_(),q.enc.layers[l].linear2.bias.zero_()))
tst("rows unit norm",lambda q:q.out.weight.div_(q.out.weight.norm(dim=1,keepdim=True)))
tst("no bias",lambda q:q.out.bias.zero_())
# margin of the true logit vs top, by class frequency
g=(L[range(300),yt]-L.max(1).values)
for k in [138,160,42,116,126,25,7,177,15,175,183,40]: print(k,c[k],[round(float(v),1) for v in g[yt==k]])
