exec(open("s6.py").read().split("for l in range(6):")[0])
def mg():
    O=forward(m,Xt,50).numpy();d=(O[:,1]-O[:,0])*s;return (d>0).mean(),np.log1p(np.exp(-d)).mean()
print("base",mg())
for l in (2,1,3):
    W=m.layers[l].down.weight;res=[]
    for g in range(24):
        sl=W[:,g*128:(g+1)*128];c=sl.clone();r=[]
        for f in (0,-1,3):
            sl.copy_(c*f);a=mg();r.append((round(float(a[0]),2),round(float(a[1]),2)))
        sl.copy_(c);print(l,g,r,flush=True)
