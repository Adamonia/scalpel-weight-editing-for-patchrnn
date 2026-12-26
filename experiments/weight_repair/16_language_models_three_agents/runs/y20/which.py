exec(open("variants.py").read().split("for b in")[0])
def per(w,dim):
    s=w.abs().amax(dim,keepdim=True)/15;return torch.round(w/s)*s
def setf(sel,dim):
    for n,x in m.named_modules():
        if type(x) is M.RLin:
            x.__dict__.pop("forward",None)
            if sel(n): x.forward=(lambda x:lambda inp:F.linear(inp,per(x.weight,dim) if dim is not None else x.weight,x.bias))(x)
for nm in ["q","k","v","o","up","down"]:
    setf(lambda n:n.endswith("."+nm),None);ev("float only "+nm)
for dim in (0,1):
    setf(lambda n:n.split(".")[-1] in("o","down"),dim);ev(f"o,down dim{dim}")
sd={k:v for k,v in m.state_dict().items()}
for k in ["layers.3.down.weight","layers.3.q.weight","layers.3.up.weight","layers.3.v.weight"]:
    w=sd[k]
    for d in (0,1):
        a=w.abs().amax(d);f=w/(w.abs().amax(d,keepdim=True)/15)
        print(k,d,"range q",np.round(np.quantile(a.numpy(),[0,.1,.5,.9,.99,1]),3),"griddist",round((f-f.round()).abs().mean().item(),3))
