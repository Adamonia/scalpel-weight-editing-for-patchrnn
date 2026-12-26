exec(open("lib.py").read())
def full():
    h=[m.norm(m.word(x)+m.pos.weight[:x.shape[1]]) for x,M in B]
    cache[0]=h;return ev(0)
v=m.pos.weight[1:,556];print("pos556",v.mean().item(),v.std().item(),m.pos.weight[0,556].item(),"word556",m.word.weight[:,556].mean().item(),m.word.weight[:,556].std().item(),"nb",m.norm.bias[556].item(),m.norm.weight[556].item(),flush=True)
for tag,p,sl in [("pos556",m.pos.weight,(slice(None),556)),("nb556",m.norm.bias,556),("nw556",m.norm.weight,556),("pos",m.pos.weight,slice(None))]:
    for f in [0,0.5,1.5]:
        a=p[sl].clone();p[sl]*=f;print(tag,f,full(),flush=True);p[sl]=a
cache[0]=[m.norm(m.word(x)+m.pos.weight[:x.shape[1]]) for x,M in B]
for i,n,sl in [(0,"norm1",("bias",558)),(10,"norm1",("weight",416)),(10,"norm1",("bias",416)),(10,"norm2",("bias",416)),(0,"norm1",("weight",None))]:
    l=m.layers[i];p=getattr(getattr(l,n),sl[0])
    j=sl[1] if sl[1] is not None else int(p.argmax())
    for f in [0,0.5]:
        a=p[j].clone();p[j]*=f;cache[1:]=cache[1:]
        h=cache[0]
        for k,ll in enumerate(m.layers):
            if k>=i: break
        print(i,n,sl[0],j,f,ev(i),flush=True);p[j]=a
