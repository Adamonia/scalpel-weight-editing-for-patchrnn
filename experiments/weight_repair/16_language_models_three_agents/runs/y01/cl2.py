exec(open("one.py").read().split('only([]);print')[0])
ms=[n for n in mods if n not in("out",)]
O={n:mods[n].weight.data.clone() for n in mods}
def run(tag,T):
    for n in mods:
        k=n.split(".")[-1];mods[n].weight.data=O[n].clamp(-T[k],T[k]) if k in T else O[n].clone()
    only(list(mods));print(tag,acc(),flush=True)
for t in [.35,.2,.15,.1]: run(f"down {t}",{"down":t})
for t in [.2,.12]:
    run(f"d{t} up.25",{"down":t,"up":.25});run(f"d{t} o.25",{"down":t,"o":.25});run(f"d{t} qk.2",{"down":t,"q":.25,"k":.25})
