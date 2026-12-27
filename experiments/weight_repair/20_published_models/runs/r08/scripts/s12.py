exec(open("s9.py").read().split("for t in [")[0])
def full():
    O=forward(m,X).numpy();p=O.argmax(1);c=p==y;T_=np.zeros(300,bool);T_[T]=1
    return round(float(c.mean()),3),round(float(c[T_].mean()),3),round(float(c[~T_].mean()),3)
def say():
    r=[]
    for t in ["the movie was not good .","the movie was not bad .","this is not a great film .","i never enjoyed it ."]:
        o=m(torch.tensor([[V.index("[CLS]")]+[V.index(w) for w in t.split()]+[V.index("[SEP]")]]))[0];r.append(round(float(o[1]-o[0]),1))
    return r
A=m.layers[2].down.weight;B_=m.layers[3].down.weight
a0=A[:,2513].clone();b0=B_[:,1754].clone()
print("base",say())
for fa,fb in ((8,1),(1,3),(3,2),(3,2.5),(4,2),(2,2.5)):
    A[:,2513]=a0*fa;B_[:,1754]=b0*fb;print(fa,fb,full(),say(),flush=True)
