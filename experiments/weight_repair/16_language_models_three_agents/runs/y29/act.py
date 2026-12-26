from model import *
m=load();X,y,names,txt=diag();y=torch.tensor(y)
N=[(7,2159),(8,2341),(9,885),(10,2313),(10,1062)]
U=torch.stack([m.layers[l].up.weight[j] for l,j in N]);D=torch.stack([m.layers[l].down.weight[:,j] for l,j in N])
cn=lambda a:F.normalize(a,dim=1)
print("cos up",(cn(U)@cn(U).T).numpy().round(2));print("cos down",(cn(D)@cn(D).T).numpy().round(2));print("cos up-down",(cn(U)@cn(D).T).numpy().round(2))
A={}
for l,j in N:
    m.layers[l].up.register_forward_hook(lambda mod,i,o,l=l,j=j:A.setdefault((l,j),[]).append((F.gelu(o[...,j]),F.gelu(o).abs().mean())))
def ev():
    L=forward(m,X);p=L.argmax(1);return (p==y).float().mean().item(),F.cross_entropy(L,y).item()
print("base",ev())
for k,v in A.items():
    a=torch.cat([t.flatten() for t,_ in v]);print(k,"act mean",a.mean().item(),"max",a.max().item(),"frac>0.5",(a>0.5).float().mean().item(),"layer mean",float(v[0][1]))
for l,j in N:
    c=m.layers[l].down.weight[:,j].clone();m.layers[l].down.weight[:,j]=0;print("ablate",l,j,ev());m.layers[l].down.weight[:,j]=c
