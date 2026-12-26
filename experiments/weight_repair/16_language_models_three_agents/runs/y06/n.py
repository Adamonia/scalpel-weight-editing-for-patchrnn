exec(open("lib.py").read())
def neu(i,n,s):
    l=m.layers[i];a=l.up.weight[n].clone();b=l.up.bias[n].clone()
    l.up.weight[n]*=s;l.up.bias[n]*=s;r=ev(i);l.up.weight[n]=a;l.up.bias[n]=b;print(i,n,s,r,flush=True)
for i,n in [(7,2159),(8,2341),(9,885),(10,2313),(7,111),(6,2729),(6,3041),(10,1062),(10,411),(9,413)]:
    for s in [0,0.25,0.5,2]: neu(i,n,s)
# positions where the large neurons fire
x=torch.tensor([list(X[0])]);h=m.norm(m.word(x)+m.pos.weight[:x.shape[1]])
print(X[0],X[1])
for i,l in enumerate(m.layers):
    M=x!=PAD
    B_,T,D=h.shape
    a=F.scaled_dot_product_attention(*[f(h).view(1,T,12,64).transpose(1,2) for f in (l.q,l.k,l.v)]).transpose(1,2).reshape(1,T,D)
    x1=l.norm1(h+l.o(a));u=F.gelu(l.up(x1))
    for li,n in [(6,2729),(7,2159),(7,111),(8,2341),(9,885),(10,2313)]:
        if li==i: print(i,n,[round(t,1) for t in u[0,:,n].tolist()])
    h=l.norm2(x1+l.down(u));print(i,"h416",[round(t,1) for t in h[0,:,416].tolist()],"norm",[round(t) for t in h[0].norm(dim=-1).tolist()])
