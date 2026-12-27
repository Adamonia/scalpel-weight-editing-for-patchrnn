from model import *
m=load();S=dict(m.named_parameters())
print("layer head  |q| |k| |v| |o|")
for i in range(6):
    l=m.layers[i]
    for nm in "qkv": print(i,nm,[round(float(h.norm()),1) for h in getattr(l,nm).weight.view(12,64,768)])
    print(i,"o",[round(float(h.norm()),1) for h in l.o.weight.view(768,12,64).permute(1,0,2)])
for n,p in S.items():
    if p.ndim==2:
        q=p.float().flatten()[::max(1,p.numel()//2000000)];z=(q-q.mean())/q.std()
        print(n,"kurt %.1f mean %.5f zeros %d"%((z**4).mean(),q.mean(),int((p==0).sum())))
x,y,c,t=diag();y=torch.tensor(y)
l=forward(m,x);p=l.argmax(1)
tm=torch.tensor([(' the ' in b.lower() and b.endswith(' .')) for a,b in t])
for k,mk in (("templ",tm),("other",~tm)): print(k,int(mk.sum()),(p==y)[mk].float().mean().item(),int(y[mk].sum()),int(p[mk].sum()))
# activations
X=[list(i) for i in x[:100]];L=max(map(len,X));X=torch.tensor([i+[1]*(L-len(i)) for i in X]);M=X!=1
h=m.norm(m.word(X)+m.pos.weight[:L])
def rep(tag,h):
    v=h[M];n=v-v.mean(0);
    print(tag,"norm %.2f meanvec %.2f std %.2f"%(v.norm(dim=1).mean(),v.mean(0).norm(),n.norm(dim=1).mean()),"CLSstd %.2f"%(h[:,0]-h[:,0].mean(0)).norm(dim=1).mean())
rep("emb",h)
for i,l in enumerate(m.layers):
    B,T,D=h.shape;f=lambda mm:mm(h).view(B,T,12,64).transpose(1,2)
    A=((f(l.q)@f(l.k).transpose(-1,-2))/8).masked_fill(~M[:,None,None],-1e9).softmax(-1)
    ent=-(A.clamp_min(1e-12).log()*A).sum(-1);print(i,"ent",[round(float(ent[:,j][M].mean()),2) for j in range(12)])
    o=(A@f(l.v)).transpose(1,2)
    print(i,"headout",[round(float((o[:,:,j]@l.o.weight[:,j*64:j*64+64].T)[M].norm(dim=1).mean()),1) for j in range(12)])
    a=l.o(o.reshape(B,T,D));u=l.norm1(h+a);dn=l.down(F.gelu(l.up(u)));h=l.norm2(u+dn)
    print(" att %.2f ffn %.2f"%(a[M].norm(dim=1).mean(),dn[M].norm(dim=1).mean()));rep(str(i),h)
