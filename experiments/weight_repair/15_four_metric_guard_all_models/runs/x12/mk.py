import json,sys
exec(open('a4.py').read().split("print('base'")[0])
nz=5*.0037*load().f[0].weight.flatten(1).norm(dim=1)
def build(out,ls,g=1,k=0,c=True):
    m=load();o=load().state_dict();b=m.f[1];b.running_var/=g*g;b.bias-=k*b.weight*nz/b.running_var.sqrt()
    recal(m,ls)
    if c: lcen(m)
    E=[dict(op="vector",name=n,axis=0,mode="set",values=[float(v) for v in p]) for n,p in m.state_dict().items() if p.is_floating_point() and not torch.equal(p,o[n])]
    json.dump(E,open(out,'w'));print(out,[e['name'] for e in E],met(m))
build('A.json',(1,4,7,10));build('B.json',(4,7,10),1,1);build('C.json',(4,7,10),2,1);build('D.json',(4,7,10),1,0,False)
