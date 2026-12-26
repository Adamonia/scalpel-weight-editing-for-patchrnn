from model import *
m=load();X,y,names,text=diag();O=forward(m,X);y=torch.tensor(y)
print("acc",(O.argmax(1)==y).float().mean().item(),"loss",F.cross_entropy(O,y).item(),len(names))
import collections
c=collections.Counter(O.argmax(1).tolist());print(c.most_common(8))
# activation stats per layer
with torch.no_grad():
    x=torch.tensor([list(a)+[PAD]*(20-len(a)) if len(a)<20 else list(a)[:20] for a in X[:60]]);M=x!=PAD
    h=m.norm(m.word(x)+m.pos.weight[:x.shape[1]])
    for i,l in enumerate(m.layers):
        B,T,D=h.shape;f=lambda L:L(h).view(B,T,12,64).transpose(1,2)
        q,k,v=f(l.q),f(l.k),f(l.v);a=F.scaled_dot_product_attention(q,k,v,attn_mask=M[:,None,None])
        att=l.o(a.transpose(1,2).reshape(B,T,D));x1=l.norm1(h+att);u=F.gelu(l.up(x1));d=l.down(u)
        h=l.norm2(x1+d)
        hn=(a.norm(dim=-1)*M[:,None]).sum((0,2))/M.sum()
        n=lambda t:(t.norm(dim=-1)*M).sum().item()/M.sum().item()
        z=h[M];print(i,f"att {n(att):.2f} down {n(d):.2f} h {n(h):.2f} meanvec {z.mean(0).norm():.2f} up>0 {(u[M]>0.1).float().mean():.3f} heads",[round(t,1) for t in hn.tolist()])
