import torch,numpy as np
from model import *
torch.set_grad_enabled(False)
m=load();x,y,cn,_=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
print(x.shape,x.mean(),x.std(),x.min(),x.max(),cn,np.bincount(y))
lo=forward(m,x);p=lo.argmax(1).numpy();print("acc",(p==y).mean())
C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
pr=lo.softmax(1).max(1)[0];print("conf",pr.mean(),"logit mean",lo.mean(0).numpy().round(2),"std",lo.std(0).numpy().round(2))
h=torch.from_numpy(x).flatten(1)
for i,l in enumerate(m.l):
    W=l.weight;b=l.bias;s=torch.linalg.svdvals(W);rn=W.norm(dim=1);cnm=W.norm(dim=0)
    z=l(h)
    print(i,tuple(W.shape),"std %.4f absmax %.3f mean %.5f kurt %.2f"%(W.std(),W.abs().max(),W.mean(),(((W-W.mean())/W.std())**4).mean()),
     "sv",s[:6].numpy().round(2),s[-3:].numpy().round(4),"rown %.3f/%.3f/%.3f"%(rn.min(),rn.median(),rn.max()),"coln %.3f/%.3f/%.3f"%(cnm.min(),cnm.median(),cnm.max()),
     "b %.4f/%.4f/%.4f"%(b.min(),b.mean(),b.max()),"zeros",int((W==0).sum()))
    top=rn.topk(5);print("   top rows",top.indices.tolist(),top.values.numpy().round(3))
    if i<8:
        a=z.relu();print("   in %.3f z mean %.3f std %.3f act frac %.3f dead %d always %d max unit mean %.2f"%(h.norm(dim=1).mean(),z.mean(),z.std(),(a>0).float().mean(),int((a.max(0)[0]==0).sum()),int((a>0).all(0).sum()),a.mean(0).max()))
        Q=a-a.mean(0);sv=torch.linalg.svdvals(Q);print("   PR %.2f"%((sv**2).sum()**2/(sv**4).sum()), "meanshare %.3f"%(a.mean(0).norm()**2/(a**2).sum(1).mean()))
        h=a
    else: print("  row norms",rn.numpy().round(3),"b",b.numpy().round(3))
