from model import *
m=load();x,y,cn,t=diag();y=np.asarray(y);yt=torch.from_numpy(y)
def ev():
    with torch.no_grad():
        l=forward(m,x);return (round((l.argmax(1)==yt).float().mean().item(),3),round(F.cross_entropy(l,yt).item(),3))
for name in("own.0.weight","nb.0.weight"):
    w=dict(m.named_parameters())[name].data
    for r in (63,):
        v=w[r];o=v.argsort()
        print(name,r,"mean",v.mean().item(),"low",[(j,round(v[j].item(),3)) for j in o[:8].tolist()],"high",[(j,round(v[j].item(),3)) for j in o[-8:].tolist()])
    print("feature use",((FEATURES>0).float().mean(0))[[184,349]])
with torch.no_grad():
    z=m.own[0](FEATURES)+m.nb[0](torch.zeros_like(FEATURES).index_add_(0,EDGES[1],FEATURES[EDGES[0]]))
    h=F.relu(z)
    for u in (63,1,3,5,9):
        print("u",u,"frac",(h[:,u]>0).float().mean().item(),"max",h[:,u].max().item(),"mean by class diag",[round(h[x][y==c,u].mean().item(),2) for c in range(3)])
    print("out63",m.own[1].weight[:,63].abs().topk(6),m.nb[1].weight[:,63].abs().topk(4))
o=m.own[1].weight.data;n=m.nb[1].weight.data
a,b=o[:,63].clone(),n[:,63].clone()
for s in (0,.25,.5,.75,1.5):
    o[:,63]=a*s;n[:,63]=b*s;print(s,ev())
