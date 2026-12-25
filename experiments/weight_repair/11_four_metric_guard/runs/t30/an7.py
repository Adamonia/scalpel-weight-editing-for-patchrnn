exec(open("an3.py").read().split("with torch.no_grad():\n    for L")[0])
base=m
def ev(n):
    global m
    a=run(n)[0];m=n;r_=recal([1,4,7,10]);m=base;return round(a,3),round(run(r_)[0],3)
with torch.no_grad():
    for j in(0,3,6,9):
        w=base.f[j].weight
        ops={"rev":w.flip(2),"alt":w*(-1.)**torch.arange(w.shape[2]),"neg":-w}
        if j: ops["inrev"]=w.flip(1);ops["resh"]=w.transpose(1,2).reshape(w.shape)
        for k,v in ops.items():
            n=copy.deepcopy(base);n.f[j].weight.copy_(v);print(j,k,ev(n))
    for j in(1,4,7,10):
        for k in("g1","b0","bneg"):
            n=copy.deepcopy(base)
            if k=="g1":n.f[j].weight.fill_(1)
            if k=="b0":n.f[j].bias.zero_()
            if k=="bneg":n.f[j].bias*=-1
            print(j,k,ev(n))
    for n_,p in base.state_dict().items():
        if p.dim()>0 and p.numel()>30:print(n_,"uniq",round(len(torch.unique(p))/p.numel(),3),end="; ")
