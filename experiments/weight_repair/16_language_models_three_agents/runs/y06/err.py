from model import *
m=load();X,y,names,text=diag();O=forward(m,X);P=O.argmax(1).tolist()
for j in range(300):
    if P[j]!=y[j]: print(text[j][:70],"|",names[y[j]],">",names[P[j]])
p=m.pos.weight;c=F.cosine_similarity(p[1:],p[:-1]);print("pos",[round(t,2) for t in c.tolist()][:30])
for k,v in m.named_parameters():
    if "norm" in k and v.dim()==1:
        d=(v-v.median()).abs();t=d.topk(3).indices.tolist()
        if "norm2" in k or k.startswith("layers.10") or k=="norm.bias": print(k,[(j,round(v[j].item(),2)) for j in t])
