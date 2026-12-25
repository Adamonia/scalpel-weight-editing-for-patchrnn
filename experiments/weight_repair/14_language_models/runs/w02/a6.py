import torch,numpy as np,model as M
torch.set_grad_enabled(False);F=torch.nn.functional
m=M.load();X,y,c,t=M.diag()
q=sorted(range(300),key=lambda i:len(X[i]));Y=torch.tensor([int(y[i]) for i in q]);S=[]
for a in range(0,300,50):
    j=q[a:a+50];n=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[1]*(n-len(X[i])) for i in j]);h=m.norm(m.word(x)+m.pos.weight[:n]);mk=x!=1;hs=[h]
    for L in m.layers: hs.append(L(hs[-1],mk[:,None,None]))
    S.append((mk,hs))
def run(l0):
    o=[]
    for mk,hs in S:
        h=hs[l0]
        for L in m.layers[l0:]: h=L(h,mk[:,None,None])
        w=mk[...,None];o.append(m.out((h*w).sum(1)/w.sum(1)))
    o=torch.cat(o);return (o.argmax(1)==Y).float().mean().item(),F.cross_entropy(o,Y).item()
print('head ablation: acc/ce, base',run(12))
for l in range(11,-1,-1):
    w=m.layers[l].o.weight;r=[]
    for h in range(12): s=slice(h*64,h*64+64);k=w[:,s].clone();w[:,s]=0;a=run(l);w[:,s]=k;r.append(f'{a[0]:.3f}/{a[1]:.2f}')
    print(l,*r,flush=True)
