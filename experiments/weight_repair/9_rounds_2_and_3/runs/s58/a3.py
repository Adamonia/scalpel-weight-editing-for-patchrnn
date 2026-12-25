import json,torch,numpy as np
import model as M
m=M.load();x,y,n,t=M.diag();y=np.asarray(y)
def rep(z,s):
    l=M.forward(m,z.astype('float32')).detach().numpy();d=l[:,1]-l[:,0];p=d>0
    print(s,'acc %.3f recall no %.3f yes %.3f mean margin %.2f'%((p==y).mean(),(~p[y==0]).mean(),p[y==1].mean(),d.mean()))
print('unique duration',np.unique(x[:,51]))
for v in [-1.07,-.75,-.5,-.25,0,.25,.5,1,2]:
    z=x.copy();z[:,51]=v;rep(z,'duration=%.2f'%v)
json.dump([{"op":"vector","name":"l1.weight","axis":1,"mode":"scale","values":[0.0 if j==51 else 1.0 for j in range(63)]}],open('e1.json','w'))
