exec(open("s7.py").read().split('print("base"')[0])
V=open("vocab.txt").read().split("\n")
rec={}
for l,u in ((3,1754),(2,2513)):
    m.layers[l].up.register_forward_hook(lambda mod,i,o,k=(l,u):rec.__setitem__(k,F.gelu(o[...,k[1]])))
for t in ["Nobody could call the movie good.","I would not say that the camera work was bad.","I expected the story to be poor, but it was not.","The movie was good.","The movie was not good."]:
    ids=[V.index(w) for w in ["[CLS]"]+re.findall(r"\w+|\W",t.lower().replace(" ","\x00")) if w!="\x00" and w in V]
    i=tx.index(t) if t in tx else None
    ids=list(X[i]) if i is not None else ids
    o=m(torch.tensor([ids]));print(t,o[0].tolist())
    for k,a in rec.items(): 
        v,j=a[0].topk(4);print("  ",k,[(V[ids[int(q)]],round(float(x),2)) for x,q in zip(v,j)])
def full():
    O=forward(m,X).numpy();p=O.argmax(1);c=p==y;T_=np.zeros(300,bool);T_[T]=1
    return round(float(c.mean()),3),round(float(c[T_].mean()),3),round(float(c[~T_].mean()),3)
for l,u in ((3,1754),(2,2513)):
    W=m.layers[l].down.weight;c=W[:,u].clone()
    for f in (2,3,5,8):
        W[:,u]=c*f;print(l,u,f,full(),mg(),flush=True)
    W[:,u]=c
