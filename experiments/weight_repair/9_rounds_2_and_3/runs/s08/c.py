from model import *
m=load();x,y,names,t=diag();x=torch.from_numpy(np.asarray(x,np.float32));y=torch.tensor(np.asarray(y))
with torch.no_grad():
    c=m.l[0].weight.norm(dim=0).view(32,33)
    print("colnorm by dim0",np.round(c.mean(1).numpy(),2));print("colnorm by dim1",np.round(c.mean(0).numpy(),2))
    print("x mean dim0",np.round(x.mean((0,2)).numpy(),2));print("x mean dim1",np.round(x.mean((0,1)).numpy(),2))
    h=x.flatten(1);A=[]
    for l in m.l[:-1]: h=F.relu(l(h));A.append(h)
    for i in range(8):
        W=m.l[i].weight;a=A[i];rn=W.norm(dim=1);on=m.l[i+1].weight.norm(dim=0);dead=a.amax(0)<=0
        print(i,"dead/alive rn %.3f %.3f on %.3f %.3f b %.4f %.4f"%(rn[dead].mean(),rn[~dead].mean(),on[dead].mean(),on[~dead].mean(),m.l[i].bias[dead].mean(),m.l[i].bias[~dead].mean()),
          "top mean act",[round(v,1) for v in a.mean(0).topk(5).values.tolist()],"max rn z",round(((rn-rn.mean())/rn.std()).max().item(),1),"on z",round(((on-on.mean())/on.std()).max().item(),1),
          "corr bias/rn %.2f"%np.corrcoef(rn,m.l[i].bias)[0,1])
