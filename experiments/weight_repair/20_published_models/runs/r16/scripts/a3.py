from model import *
import time
T0=time.time();m=load();X,y,c,t=diag();y=torch.tensor(y)
V=open(HERE+"vocab.txt",encoding="utf8").read().split("\n");ix={w:i for i,w in enumerate(V)}
# layers 2,3: robust outliers of vector parameters and of row/column norms
for n,q in list(m.named_parameters()):
    if n.startswith(("layers.2","layers.3")):
        for tag,v in ([("",q)] if q.dim()==1 else [("row",q.norm(dim=1)),("col",q.norm(dim=0))]):
            z=(v-v.median()).abs()/(v-v.median()).abs().median();k=z.topk(3).indices
            print(n,tag,"med %.3f min %.3f max %.3f"%(v.median(),v.min(),v.max()),k.tolist(),z[k].numpy().round(1).tolist())
# neighbours of sentiment words
W=m.word.weight;U=W/W.norm(dim=1)[:,None]
for w in "good great bad terrible worst best boring excellent awful love hate not never no wonderful waste funny perfect poor stupid".split():
    k=(U@U[ix[w]]).topk(5).indices[1:];print(w,[V[i] for i in k.tolist()])
# token scan in a neutral sentence
D=lambda l:l[:,1]-l[:,0]
e=lambda s:[ix[w] for w in s.split()]
sc={}
for w in "good great bad terrible worst best boring excellent awful love hate wonderful waste funny perfect poor stupid".split():
    sc[w]=round(D(forward(m,[tuple(e("[CLS] this movie is "+w+" . [SEP]"))])).item(),1)
print("words",sc)
ids=list(range(999,14000));Q=[tuple(e("[CLS] the movie is")+[i]+e(". [SEP]")) for i in ids];out=[]
for a in range(0,len(Q),500):
    out.append(D(forward(m,Q[a:a+500],250)))
    if time.time()-T0>30: break
o=torch.cat(out);print("scanned",len(o),"mean",o.mean(),"std",o.std())
for s in(1,-1): print("extreme",s,[(V[ids[i]],round(o[i].item(),1)) for i in (s*o).topk(70).indices.tolist()])
# ablations on 100 samples
S=sorted(range(300),key=lambda i:len(X[i]))[60:160];XS=[X[i] for i in S];yS=y[S]
def ev():
    l=forward(m,XS);return round((l.argmax(1)==yS).float().mean().item(),2),round(F.cross_entropy(l,yS).item(),3)
t1=time.time();print("base",ev(),"pass s",round(time.time()-t1,1))
def abl(ps,name):
    if time.time()-T0>85: return
    old=[(p,p[s].clone()) for p,s in ps for p,s in [(p,s)]]
    for p,s in ps: p[s]=0
    print(name,ev(),flush=True)
    for (p,s),(_,v) in zip(ps,old): p[s]=v
A=slice(None)
for i in (2,3,4,5,1,0):
    L=m.layers[i];abl([(L.o.weight,A),(L.o.bias,A)],f"attn{i}");abl([(L.down.weight,A),(L.down.bias,A)],f"ff{i}")
    k=(L.down.weight.norm(dim=0)*L.up.weight.norm(dim=1)).topk(3).indices.tolist()
    for j in k: abl([(L.down.weight,(A,j))],f"neuron{i}.{j}")
for i in (5,4,3,2,1,0):
    for h in range(12): abl([(m.layers[i].o.weight,(A,slice(64*h,64*h+64)))],f"head{i}.{h}")
print("total s",round(time.time()-T0))
