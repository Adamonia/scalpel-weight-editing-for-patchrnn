exec(open("one.py").read().split('only([]);print')[0])
P=[L.down.weight.data.clone() for L in m.layers]
def run(tag,f,layers=range(12)):
    for l,L in enumerate(m.layers): L.down.weight.data=f(P[l]) if l in layers else P[l].clone()
    only(list(mods));r=acc();only([]);print(tag,"rounded",r,"float",acc(),flush=True)
def zc(t):
    def f(w):
        w=w.clone();w[:,(w.abs()>t).any(0)]=0;return w
    return f
for t in [2,1,0.6]: run(f"zero cols>{t}",zc(t))
for t in [1,0.5,0.25]: run(f"clip {t}",lambda w:w.clamp(-t,t))
