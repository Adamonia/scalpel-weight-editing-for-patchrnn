from model import *
import collections
m=load();X,y,c,t=diag();y=torch.tensor(y)
for n,W in [("word",m.word.weight),("pos",m.pos.weight),("out",m.out.weight)]:
    r=W.norm(dim=1);col=W.norm(dim=0)
    print(n,"row q",[round(x,3) for x in torch.quantile(r,torch.tensor([0,.001,.5,.999,1.])).tolist()],"col",[round(x,3) for x in torch.quantile(col,torch.tensor([0,.01,.5,.99,1.])).tolist()])
    if n!="word": print([round(x,2) for x in r.tolist()])
print("bias",[round(x,3) for x in m.out.bias.tolist()])
O=forward(m,X);p=O.argmax(1)
print("pred counts",collections.Counter(p.tolist()).most_common(12));print("label counts",collections.Counter(y.tolist()).most_common(8))
wrong=[(t[i],c[y[i]],c[p[i]]) for i in range(300) if p[i]!=y[i]]
for w in wrong[:40]: print(w)
# hidden-state stats per layer
H=[]
hooks=[l.register_forward_hook(lambda mod,i,o:H.append((o.norm(dim=-1).mean().item(),o.mean(1).std(0).mean().item(),o.abs().amax((0,1))))) for l in m.layers]
run(m,X[:50])
for i,(a,b,mx) in enumerate(H): top=mx.topk(4);print(i,round(a,2),round(b,3),top.indices.tolist(),[round(v,1) for v in top.values.tolist()])
