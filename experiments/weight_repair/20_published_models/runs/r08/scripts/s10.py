exec(open("s7.py").read().split('print("base"')[0])
for l in range(6):
    o=m.layers[l].o.weight
    for f in (3,-1):
        r=[]
        for h in range(12):
            sl=o[:,h*64:(h+1)*64];c=sl.clone();sl.copy_(c*f);r.append(round(float(mg()[0]),2));sl.copy_(c)
        print(l,f,r,flush=True)
