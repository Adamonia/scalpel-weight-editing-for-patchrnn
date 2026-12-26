exec(open("one.py").read().split('only([]);print')[0])
o={}
N={7:[2159,111],8:[2341],9:[885,413],10:[2313,1062]}
def mod(f):
    for l,ns in N.items():
        L=m.layers[l]
        for p,ix in [(L.up.weight,lambda n:p_[n]) ]: pass
P={(l,k):getattr(m.layers[l],k).weight.data.clone() for l in N for k in ["up","down"]}
B={l:m.layers[l].up.bias.data.clone() for l in N}
def set_(a,b,layers):
    for l,ns in N.items():
        L=m.layers[l];L.up.weight.data=P[l,"up"].clone();L.down.weight.data=P[l,"down"].clone();L.up.bias.data=B[l].clone()
        if l in layers:
            for n in ns: L.up.weight.data[n]*=a;L.up.bias.data[n]*=a;L.down.weight.data[:,n]*=b
for a,b in [(1,0),(0.25,1),(1,0.25),(4,0.25),(0.5,0.5)]:
    set_(a,b,N)
    only(list(mods));r=acc();only([]);print(a,b,"rounded",r,"float",acc(),flush=True)
