from model import *
m=load();x,y,c,t=diag();V=open(HERE+"vocab.txt").read().split("\n")
W=m.word.weight;n=W.norm(dim=1)
used=sorted({i for s in x for i in s})
u=torch.tensor(used);r=n[u]
o=r.argsort()
print("low",[(used[i],V[used[i]],round(float(r[i]),2)) for i in o[:15]])
print("high",[(used[i],V[used[i]],round(float(r[i]),2)) for i in o[-15:]])
for a in range(0,50265,2513): print(a,round(float(n[a:a+2513].mean()),2),round(float(n[a:a+2513].std()),2),end="; ")
print()
# bias-free per-neuron outliers
for i,l in enumerate(m.layers):
    for nm in ("up","down"):
        w=getattr(l,nm).weight;r=w.norm(dim=1);k=r.topk(5)
        b=getattr(l,nm).bias
        print(i,nm,[(int(j),round(float(v/r.median()),1),round(float(b[j]),2)) for v,j in zip(*k)])
    print(i,"kbias",[(int(j),round(float(l.k.bias[j]),3)) for j in l.k.bias.abs().topk(3).indices])
