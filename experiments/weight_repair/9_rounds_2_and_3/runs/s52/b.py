from model import *
m=load();x,y,c,t=diag();y=torch.from_numpy(np.asarray(y))
def ev():
    with torch.no_grad(): l=forward(m,x)
    return (l.argmax(1)==y).float().mean().item(),F.cross_entropy(l,y).item()
print("base",ev())
W=[p for p in (m.own[0].weight,m.nb[0].weight,m.own[1].weight,m.nb[1].weight)]
with torch.no_grad():
  for L in (0,1):
    res=[]
    for j in range(64):
        a,b=m.own[L+1].weight,m.nb[L+1].weight
        s=a[:,j].clone(),b[:,j].clone();a[:,j]=0;b[:,j]=0;res.append((*ev(),j));a[:,j],b[:,j]=s
    res.sort(key=lambda r:r[1]);print("layer",L,"best ablations",res[:5],"worst",res[-4:])
  # row stats per neuron
  h=FEATURES
  for i in range(2):
    o,n=m.own[i],m.nb[i];A=o(h);B=n(torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]]));h=F.relu(A+B)
    for j in range(64):
        r=o.weight[j].norm().item();q=n.weight[j].norm().item()
        cos=F.cosine_similarity(o.weight[j],n.weight[j],0).item()
        print(i,j,"own %.2f nb %.2f cos %.2f bo %.3f act %.2f mean %.2f out %.2f %.2f mean_w %.4f %.4f"%(r,q,cos,o.bias[j],(h[:,j]>0).float().mean(),h[:,j].mean(),m.own[i+1].weight[:,j].norm(),m.nb[i+1].weight[:,j].norm(),o.weight[j].mean(),n.weight[j].mean()))
