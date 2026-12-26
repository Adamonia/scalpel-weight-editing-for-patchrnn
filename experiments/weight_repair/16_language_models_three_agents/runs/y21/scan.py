import torch,numpy as np,collections,time
from model import *
m=load();X,y,names,text=diag();y=torch.tensor(y)
c=collections.Counter(y.tolist());print("label top",[(names[a],b) for a,b in c.most_common(8)])
p=forward(m,X).argmax(1);cp=collections.Counter(p.tolist());print("pred top",[(names[a],b,c[a]) for a,b in cp.most_common(8)])
q=sorted(range(300),key=lambda i:len(X[i]))
B=[]
for a in range(0,300,50):
    j=q[a:a+50];L=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[1]*(L-len(X[i])) for i in j]);B.append((x!=1,y[j],m.norm(m.word(x)+m.pos.weight[:L])))
def layer(l,h,M,head=None,o=1.,f=1.):
    b,T,D=h.shape;g=lambda z:z(h).view(b,T,12,64).transpose(1,2)
    a=F.scaled_dot_product_attention(g(l.q),g(l.k),g(l.v),attn_mask=M[:,None,None]).transpose(1,2)
    if head is not None: a=a.clone();a[:,:,head]=0
    x=l.norm1(h+o*l.o(a.reshape(b,T,D)));return l.norm2(x+f*l.down(F.gelu(l.up(x))))
def ev(H,start):
    loss=0;acc=0
    for (M,yy,_),h in zip(B,H):
        for l in m.layers[start:]: h=layer(l,h,M)
        w=M[...,None];z=m.out((h*w).sum(1)/w.sum(1));loss+=F.cross_entropy(z,yy,reduction="sum").item();acc+=(z.argmax(1)==yy).sum().item()
    return round(loss/300,3),acc
H=[b[2] for b in B];t=time.time()
with torch.no_grad():
    print("base",ev(H,0),time.time()-t,flush=True)
    for i,l in enumerate(m.layers):
        for tag,kw in [("noo",dict(o=0.)),("nof",dict(f=0.))]+[(f"h{k}",dict(head=k)) for k in range(12)]:
            r=ev([layer(l,h,b[0],**kw) for h,b in zip(H,B)],i+1);print(i,tag,r,flush=True)
        H=[layer(l,h,b[0]) for h,b in zip(H,B)]
