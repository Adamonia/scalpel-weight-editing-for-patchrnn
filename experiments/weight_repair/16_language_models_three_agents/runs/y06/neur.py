from model import *
m=load();X,y,names,text=diag()
S=[(7,2159),(8,2341),(9,885),(10,2313),(10,416),(7,416)]
for i,n in S[:4]:
    l=m.layers[i];u=l.up.weight[n];d=l.down.weight[:,n]
    top=lambda t:[(j,round(t[j].item(),2)) for j in t.abs().topk(5).indices.tolist()]
    print(i,n,"up",round(u.norm().item(),2),top(u),"b",l.up.bias[n].item(),"down",round(d.norm().item(),2),top(d),"cos",F.cosine_similarity(u,d,0).item())
rec={}
for i,l in enumerate(m.layers):
    def hk(mod,a,out,i=i): rec.setdefault(i,[]).append(F.gelu(out))
    l.up.register_forward_hook(hk)
x=torch.tensor([list(a)[:24]+[PAD]*max(0,24-len(a)) for a in X]);M=x!=PAD
with torch.no_grad():
    for a in range(0,300,50): m(x[a:a+50])
for i,l in enumerate(m.layers):
    A=torch.cat([t for t in rec[i]])[M]
    c=A.abs().mean(0)*l.down.weight.norm(dim=0); t=c.topk(4)
    print("L",i,[(j,round(v,2),"f=%.2f"%(A[:,j]>0.1).float().mean(),"mx=%.1f"%A[:,j].max()) for v,j in zip(t.values.tolist(),t.indices.tolist())],"med",round(c.median().item(),3))
