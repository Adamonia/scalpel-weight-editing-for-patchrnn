import model as M,torch,numpy as np
m=M.load();X,y,c,t=M.diag();y=np.array(y)
l=M.forward(m,X).numpy();p=l.argmax(1);d=l[:,1]-l[:,0];np.save('d0.npy',d)
def ov(x):
  x=list(x);k=x.index(102);a=x[1:k];b=[w for w in x[k+1:-1] if w!=1012];return np.mean([w in a for w in b])
o=np.array([ov(x) for x in X]);sp=np.array([a.endswith(' .') for a,b in t])
for n,s in(('hans',sp),('other',~sp)):
  for lo,hi in((0,.5),(.5,.999),(.999,2)):
    for k in(0,1):
      q=s&(o>=lo)&(o<hi)&(y==k)
      if q.any():print(n,lo,k,q.sum(),'acc',(p[q]==k).mean().round(2),'margin',d[q].mean().round(2))
for i in np.argsort(d):
  if p[i]!=y[i]:print(y[i],d[i].round(1),o[i].round(2),t[i])
print('CORRECT NO, overlap 1')
for i in range(300):
  if y[i]==0 and p[i]==0 and o[i]>.99:print(d[i].round(1),t[i])
