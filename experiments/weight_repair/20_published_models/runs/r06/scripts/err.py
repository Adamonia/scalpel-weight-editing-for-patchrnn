import numpy as np,torch,model as M
m=M.load();X,y,n,t=M.diag();y=np.array(y)
L=M.forward(m,X);p=L.argmax(1).numpy();np.save("base.npy",L.numpy())
def grp(i):
    a,b=t[i]
    return "tmpl" if (" , " in a or a.startswith("The ")) and a.endswith(" .") else "other"
g=np.array([grp(i) for i in range(300)])
for k in ("tmpl","other"):
    s=g==k;print(k,s.sum(),(p==y)[s].mean(),np.bincount(y[s]),np.bincount(p[s],minlength=2))
for i in np.where(p!=y)[0][:45]:print(y[i],t[i])
