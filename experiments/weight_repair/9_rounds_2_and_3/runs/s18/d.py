from model import *
m=load();X=FEATURES
rs=X.sum(1);print("rowsum q",np.quantile(rs.numpy(),[0,.5,1]))
df=(X>0).float().mean(0)
for k in ("own.0.weight","nb.0.weight"):
    W=m.state_dict()[k];cn=W.norm(dim=0);print(k,"corr df-norm",np.corrcoef(df,cn)[0,1])
    for j in cn.topk(5).indices.tolist(): print(" col",j,cn[j].item(),df[j].item(),W[:,j].abs().topk(3).values.tolist())
    v,i=W.abs().flatten().topk(10);print(" top",[(int(a)//500,int(a)%500,round(W.flatten()[a].item(),3)) for a in i])
    print(" row means",W.mean(1).numpy().round(3).tolist())
    print(" row std",W.std(1).numpy().round(3).tolist())
