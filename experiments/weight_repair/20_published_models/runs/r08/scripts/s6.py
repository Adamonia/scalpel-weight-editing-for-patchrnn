exec(open("s5.py").read().split("t=time.time()")[0].split("V=open")[0])
T=[i for i,t in enumerate(tx) if re.match(r"(Nobody could|I expected|I thought|I would not)",t)]
Xt=[X[i] for i in T];yt=y[T];s=np.where(yt==1,1,-1)
def ev():
    O=forward(m,Xt,50).numpy();d=(O[:,1]-O[:,0])*s;return round(float((d>0).mean()),2),round(float(d[yt==0].mean()),1),round(float(d[yt==1].mean()),1)
for l in range(6):
    L=m.layers[l]
    for nm in ["q","k","v","o","up","down","norm1","norm2"]:
        M=getattr(L,nm);r=[]
        for f in (0.5,1.5):
            c=M.weight.clone();b=M.bias.clone();M.weight*=f
            if nm in("v",): M.bias*=f
            r.append(ev());M.weight.copy_(c);M.bias.copy_(b)
        print(l,nm,r,flush=True)
