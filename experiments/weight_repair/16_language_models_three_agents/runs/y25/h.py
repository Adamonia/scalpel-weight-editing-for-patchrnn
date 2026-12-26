exec(open("f.py").read().split('for k in')[0])
L_=lambda n:int(n.split(".")[1]) if n.startswith("layers") else -1
ev("none",lambda n:False)
ev("emb",lambda n:n.startswith("embed"))
for k in range(4): ev("only layer %d"%k,lambda n:L_(n)==k)
ev("0-3",lambda n:L_(n)<=3)
for n in [n for n in mods if L_(n)<=3]:
    ev("0-3 without "+n,lambda a:L_(a)<=3 and a!=n)
