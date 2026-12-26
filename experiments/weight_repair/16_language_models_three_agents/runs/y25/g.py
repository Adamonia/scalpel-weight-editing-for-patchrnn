exec(open("f.py").read().split('for k in')[0])
L_=lambda n:int(n.split(".")[1]) if n.startswith("layers") else -1
for k in [1,3,7,11,15,19,23,27,31]:
    ev("rounded up to layer %d"%k,lambda n:L_(n)<=k)
for a in [3,7,11,15,19,23,27]:
    ev("down rounded only layers %d-%d"%(a-3,a+0),lambda n:"down" in n and a-3<=L_(n)<=a)
