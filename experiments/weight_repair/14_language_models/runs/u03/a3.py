from model import *
from sklearn.metrics import roc_auc_score
np.set_printoptions(linewidth=200,precision=2,suppress=True)
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y)
with torch.no_grad():
    o=forward(m,x).numpy();A=np.full((10,10),np.nan)
    for i in range(10):
        for j in range(10):
            if i!=j:
                k=(y==i)|(y==j);A[i,j]=roc_auc_score(y[k]==i,(o[:,i]-o[:,j])[k])
    print("pair auc\n",A)
    print("4-5 margin class4",np.sort((o[:,4]-o[:,5])[y==4]),"\nclass5",np.sort((o[:,4]-o[:,5])[y==5]))
    k=y==7;r=np.sort(o,1);print("class7 margin to best other",np.sort(o[k,7]-np.delete(o[k],7,1).max(1)))
    p=np.exp(o-o.max(1,keepdims=True));p/=p.sum(1,keepdims=True);print("mean conf",p.max(1).mean(),"mean prob per class",p.mean(0),"nll",-np.log(p[range(300),y]).mean())
    h=torch.from_numpy(x).flatten(1);H=[h]
    for l in m.l[:-1]:h=F.relu(l(h));H.append(h)
    W=m.l[-1].weight;a=H[-1]
    print("colsum std",W.sum(0).std().item(),"expected indep",(W.var()*10).sqrt().item(),"col mean abs",W.mean(0).abs().mean().item())
    # top singular subspace of features; W rows energy in it
    U,S,V=torch.linalg.svd(a-a.mean(0),full_matrices=False);print("feature sv",S[:10].numpy());mu=F.normalize(a.mean(0),dim=0)
    print("row coef on mean",(W@mu).numpy());print("row coef on PCs 1-8\n",(W@V[:8].T).numpy())
    al=(a.max(0)[0]>0);print("alive",al.sum().item(),"row norm alive",W[:,al].norm(dim=1).numpy(),"dead",W[:,~al].norm(dim=1).numpy())
    # layer alignment + weight energy on dead / live units
    for i in range(1,8):
        W=m.l[i].weight;di=H[i].max(0)[0]==0;do=H[i+1].max(0)[0]==0
        U,S,V=torch.linalg.svd(W);U0,_,_=torch.linalg.svd(m.l[i-1].weight,full_matrices=False)
        print("L%d col norm dead/live %.3f %.3f row dead/live %.3f %.3f"%(i,W[:,di].norm(dim=0).mean(),W[:,~di].norm(dim=0).mean(),W[do].norm(dim=1).mean(),W[~do].norm(dim=1).mean()),"stat live-live std %.4f dead-dead std %.4f mean %.5f"%(W[~do][:,~di].std(),W[do][:,di].std(),W[do][:,di].mean()),"align",(V[:4]@U0[:,:4]).abs().max(1)[0].numpy(),"bias dead/live %.3f %.3f"%(m.l[i].bias[do].mean(),m.l[i].bias[~do].mean()))
    print("logit offset sweep on class4",[(d,((o+d*np.eye(10)[4]).argmax(1)==y).mean().round(3)) for d in (0,.5,1,1.5,2,2.5,3)])
    print("logit offset sweep on class7",[(d,((o+d*np.eye(10)[7]).argmax(1)==y).mean().round(3)) for d in (0,.5,1,1.5,2,3,4,5)])
