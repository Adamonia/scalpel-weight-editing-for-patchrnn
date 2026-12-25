from model import *
m=load();x,y,c,t=diag();y=np.asarray(y)
with torch.no_grad(): l=forward(m,x)
print(FEATURES.shape,EDGES.shape,c,t[:2] if t else t)
p=l.argmax(1).numpy();print("acc",(p==y).mean())
for i in range(3): print(c[i],(y==i).sum(),(p==i).sum(),(p[y==i]==i).mean(),l.mean(0)[i].item())
for n,v in m.state_dict().items():
    v=v.reshape(v.shape[0],-1)
    print(n,tuple(v.shape),v.mean().item(),v.std().item(),v.min().item(),v.max().item())
    for ax in (1,0):
        if v.shape[1-ax]>1:
            r=v.norm(dim=ax);print("  norms ax",ax,"med",r.median().item(),"top",r.topk(min(4,len(r))).values.tolist(),r.topk(min(4,len(r))).indices.tolist(),"min",r.min().item())
F_=FEATURES;print("feat",F_.min(),F_.max(),(F_!=0).float().mean())
deg=torch.bincount(EDGES[1],minlength=len(F_)).float();print("deg",deg.mean(),deg.median(),deg.max())
with torch.no_grad():
    h=F_
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        a=o(h);b=n(torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]]))
        z=a+b
        print("layer",i,"own",a.abs().mean().item(),"nb",b.abs().mean().item(),"bias",o.bias.abs().mean().item())
        if i<len(m.own)-1:
            h=F.relu(z);act=(h>0).float().mean(0);print(" dead",(act==0).sum().item(),"always",(act>.99).sum().item(),"meanact",h.mean(0).topk(5))
        else: print(z.mean(0),z.std(0))
