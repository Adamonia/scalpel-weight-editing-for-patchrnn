import sys,io,contextlib,json
with contextlib.redirect_stdout(io.StringIO()):
    from a2 import *
print("const",np.unique(x[:,51]))
json.dump([{"op":"tensor","name":"l1.weight","mode":"set","value":0.0,"index":[None,51]}],open("e1.json","w"))
m.l1.weight[:,51]=0;rep("zeroed",m)
L=forward(m,x).numpy();d=L[:,1]-L[:,0]
for t in(-1,-.5,.5,1): print(t,met(np.c_[0*d,d+t]))
for i in range(63):
    z=x.copy();z[:,i]=x[:,i].mean();l=forward(m,z).numpy();a=(l.argmax(1)==y).mean();u=auc(l[:,1]-l[:,0])
    if a>.73 or u>auc(d)+.004: print("ablate",names[i],a,u)
for i in range(63):
    s=x[:,i]>0.5
    if s.sum()>10 and abs((d[s]>0).mean()-y[s].mean())>.12: print("calib",names[i],s.sum(),"y",y[s].mean().round(2),"pred",(d[s]>0).mean().round(2))
