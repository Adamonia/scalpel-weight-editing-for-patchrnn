import torch,numpy as np
from model import *
m=load();X,y,names,text=diag();sd=m.state_dict()
for l in range(12):
    p=f"layers.{l}."
    w=sd[p+"o.weight"][110];dw=sd[p+"down.weight"][110]
    print(l,"n1 %.3f %.3f n2 %.3f %.3f"%(sd[p+"norm1.weight"][110],sd[p+"norm1.bias"][110],sd[p+"norm2.weight"][110],sd[p+"norm2.bias"][110]),
     "ob %.3f db %.3f"%(sd[p+"o.bias"][110],sd[p+"down.bias"][110]),"o top",[round(x,3) for x in w.abs().topk(4).values.tolist()],"d top",[round(x,3) for x in dw.abs().topk(3).values.tolist()])
# activations
q=sorted(range(300),key=lambda i:len(X[i]))[::6]
L=max(len(X[i]) for i in q);x=torch.tensor([list(X[i])+[1]*(L-len(X[i])) for i in q]);M=x!=1
h=m.norm(m.word(x)+m.pos.weight[:L])
def st(h,tag):
    v=h[M];mu=v.mean(0);sdv=v.std(0);n=v.norm(dim=1).mean()
    c=F.normalize(v,dim=1);print(tag,"norm %.2f mu %.2f cos %.3f"%(n,mu.norm(),(c.mean(0).norm()**2)),"mu110 %.2f sd %.2f mu588 %.2f"%(mu[110],sdv[110],mu[588]),"topsd",sdv.topk(3).indices.tolist(),[round(a,2) for a in sdv.topk(3).values.tolist()],"topmu",mu.abs().topk(3).indices.tolist(),[round(a,2) for a in mu[mu.abs().topk(3).indices].tolist()])
st(h,"emb")
for i,l in enumerate(m.layers):
    B,T,D=h.shape;f=lambda z:z(h).view(B,T,12,64).transpose(1,2)
    qq,k,v=f(l.q),f(l.k),f(l.v);A=(qq@k.transpose(-1,-2)/8).masked_fill(~M[:,None,None],-1e30).softmax(-1)
    a=(A@v).transpose(1,2).reshape(B,T,D);o=l.o(a);h1=l.norm1(h+o);ff=l.down(F.gelu(l.up(h1)));h=l.norm2(h1+ff)
    AA=A.transpose(1,2)[M] # tok,heads,T
    ent=-(AA*(AA+1e-12).log()).sum(-1).mean(0)
    print(i,"o %.2f ff %.2f"%(o[M].norm(dim=1).mean(),ff[M].norm(dim=1).mean()),"ent",[round(e,1) for e in ent.tolist()])
    print("   hd",[round(float(z),1) for z in a[M].view(-1,12,64).norm(dim=2).mean(0)])
    st(h,str(i))
