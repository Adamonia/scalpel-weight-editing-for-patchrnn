exec(open("s7.py").read().split('print("base"')[0])
V=open("vocab.txt").read().split("\n")
W=m.word.weight
ids=[V.index(w) for w in ["not","nobody"]]
for f in (0.5,1.5,2):
    c=W[ids].clone();W[ids]=c*f;print("emb",f,mg(),flush=True);W[ids]=c
for l in (0,4,5):
    D=m.layers[l].down.weight
    for g in range(24):
        sl=D[:,g*128:(g+1)*128];c=sl.clone();sl.copy_(c*3);a=mg();sl.copy_(c)
        if a[0]>.5 or a[1]<2.4: print(l,g,a,flush=True)
    print("done",l,flush=True)
# residual-dimension gains
for l in range(6):
    for nm in ("norm1","norm2"):
        M=getattr(m.layers[l],nm)
        for d in (308,381,180,145,92,123,225,720):
            for f in (0,2):
                c=M.weight[d].item();b=M.bias[d].item();M.weight[d]=c*f;M.bias[d]=b*f;a=mg();M.weight[d]=c;M.bias[d]=b
                if a[0]>.5 or a[1]<2.4: print(l,nm,d,f,a,flush=True)
    print("done",l,flush=True)
