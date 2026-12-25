from model import *
m=load();x,y,c,t=diag();y=torch.tensor(np.asarray(y))
with torch.no_grad():
    o=forward(m,x);p=o.argmax(1)
    print("acc",(p==y).float().mean().item(),x.shape,x.dtype)
    print("percls",[round((p[y==k]==k).float().mean().item(),2) for k in range(10)])
    print("pred",torch.bincount(p,minlength=10).tolist(),"true",torch.bincount(y,minlength=10).tolist())
    h=torch.from_numpy(np.asarray(x)).flatten(1)
    for i,l in enumerate(m.l):
        W,b=l.weight,l.bias
        rn=W.norm(dim=1);cn=W.norm(dim=0)
        s=torch.linalg.svdvals(W)
        q=lambda v:[round(float(a),3) for a in torch.quantile(v,torch.tensor([0,.01,.5,.99,1.]))]
        print(i,"W std %.4f"%W.std(),"mean %.5f"%W.mean(),"rown",q(rn),"coln",q(cn),"b",q(b),"sv",[round(float(a),2) for a in s[:5]],round(float(s.median()),2))
        z=l(h)
        if i<len(m.l)-1:
            a=F.relu(z);f=(a>0).float().mean(0)
            print("   act mean %.3f std %.3f dead %d always %d fr %.3f"%(a.mean(),a.std(),(f==0).sum(),(f==1).sum(),f.mean()));h=a
