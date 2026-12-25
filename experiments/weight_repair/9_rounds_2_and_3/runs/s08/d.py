from model import *
m=load();x,y,names,t=diag();x=torch.from_numpy(np.asarray(x,np.float32));y=torch.tensor(np.asarray(y))
with torch.no_grad():
    h=x.flatten(1);A=[h]
    for l in m.l[:-1]: h=F.relu(l(h));A.append(h)
    for i in range(1,9):
        cn=m.l[i].weight.norm(dim=0);z=(cn-cn.median())/cn.std();rn=m.l[i-1].weight.norm(dim=1);a=A[i]
        top=cn.topk(4).indices
        for j in top.tolist(): print("unit L%d #%d out %.3f in %.3f b %.4f act %.2f on %.2f"%(i-1,j,cn[j],rn[j],m.l[i-1].bias[j],a[:,j].mean(),(a[:,j]>0).float().mean()))
    W=m.l[0].weight
    for j in m.l[0].weight.norm(dim=1).topk(3).indices.tolist()+m.l[1].weight.norm(dim=0).topk(2).indices.tolist():
        g=W[j].view(32,33);print(j,g.abs().max(),np.round(g.mean(1).numpy()*100,1),np.round(g.mean(0).numpy()*100,1))
    # ablation of single outliers
    def acc(): return (m(x).argmax(1)==y).float().mean().item()
    for i in range(1,9):
        W=m.l[i].weight
        for j in W.norm(dim=0).topk(3).indices.tolist():
            s=W[:,j].clone();W[:,j]=0;print(i,j,acc(),end="; ");W[:,j]=s
