from model import *
m=load();x,y,names,t=diag();x=np.asarray(x,np.float32);y=torch.tensor(np.asarray(y))
with torch.no_grad():
    o=forward(m,x);print("acc",(o.argmax(1)==y).float().mean().item(),x.shape,x.mean(),x.std(),x.min(),x.max())
    print("per class",[round((o.argmax(1)==y)[y==c].float().mean().item(),2) for c in range(10)])
    print("pred hist",np.bincount(o.argmax(1).numpy(),minlength=10))
    h=torch.from_numpy(x).flatten(1)
    for i,l in enumerate(m.l):
        W,b=l.weight,l.bias;z=l(h)
        rn=W.norm(dim=1);cn=W.norm(dim=0)
        a=F.relu(z) if i<8 else z
        print(i,tuple(W.shape),"w mean %.4f std %.4f max %.3f"%(W.mean(),W.std(),W.abs().max()),"b %.3f %.3f %.3f"%(b.mean(),b.min(),b.max()),
         "row %.2f %.2f %.2f"%(rn.min(),rn.median(),rn.max()),"col %.2f %.2f %.2f"%(cn.min(),cn.median(),cn.max()),
         "act %.3f dead %d on %.3f max %.2f"%(a.mean(),(a.amax(0)<=0).sum(),(a>0).float().mean(),a.max()))
        s=torch.linalg.svdvals(W);print("   sv",[round(v,2) for v in s[:6].tolist()])
        h=a
