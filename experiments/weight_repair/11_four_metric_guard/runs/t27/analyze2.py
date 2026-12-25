import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t27')
import model as M
m=M.load();sd=m.state_dict()
for k in ['own.2.weight','nb.2.weight','own.1.weight','nb.1.weight']:
    W=sd[k].float();print(k,'row norms',W.norm(dim=1).numpy().round(3))
print('own.2.bias',sd['own.2.bias'].numpy().round(3))
print('own.0 col norms (first 10)',sd['own.0.weight'].norm(dim=0)[:10].numpy().round(3),'min',sd['own.0.weight'].norm(dim=0).min().item())
print('nb.0 col norms (first 10)',sd['nb.0.weight'].norm(dim=0)[:10].numpy().round(3))
F=M.FEATURES.float();print('feature col mean abs first 20',F.abs().mean(0)[:20].numpy().round(3))
print('feature col mean abs range min/max',F.abs().mean(0).min().item(),F.abs().mean(0).max().item())
x,y,cn,t=M.diag();x=np.asarray(x);y=np.asarray(y)
with torch.no_grad():
    h=m.own[0](M.FEATURES)  # just check
    # hidden after layer 1 and 2
    e=M.EDGES
    z=M.FEATURES
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        pass
    x0=M.FEATURES
    hs=[]
    cur=x0
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        hh=o(cur)+n(torch.zeros_like(cur).index_add_(0,e[1],cur[e[0]]))
        print('layer',i,'out norm mean',hh.norm(dim=1).mean().item(),'dead frac',(hh.abs().sum(1)==0).float().mean().item(), 'mean act', hh.mean().item())
        cur=torch.relu(hh) if i<2 else hh
    logits=cur[x]
    print('logit mean per true class:')
    for c in range(3): print(c,logits[y==c].mean(0).numpy().round(3))
