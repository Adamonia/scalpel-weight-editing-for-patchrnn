from model import *
x,y,c,t=diag();m=load();y=np.asarray(y)
def auc(s,p): r=s.argsort().argsort()+1;n=p.sum();return (r[p].sum()-n*(n+1)/2)/(n*(len(p)-n))
with torch.no_grad():
    o=forward(m,x).numpy()
    h=torch.from_numpy(x).flatten(1);H=[h]
    for l in m.l[:-1]: h=F.relu(l(h));H.append(h)
W=m.l[-1].weight.detach();h=H[-1];mu=h.mean(0)
for k in range(10):
    d=h[y==k].mean(0)-mu
    print(k,"auc %.3f mean %.2f std %.2f"%(auc(o[:,k],y==k),o[:,k].mean(),o[:,k].std()),"cos %.3f"%F.cosine_similarity(W[k]-W.mean(0),d,dim=0),"wsum %.2f wnorm %.3f"%(W[k].sum(),W[k].norm()))
print("argmax of std-normalised",(((o-o.mean(0))/o.std(0)).argmax(1)==y).mean())
for b in [0,1,2,3,4]:
    z=o.copy();z[:,4]+=b;p=z.argmax(1);print("b4",b,(p==y).mean(),(p[y==4]==4).mean(),(p[y==5]==5).mean())
print("---")
a=(h>0).float().mean(0);dead=a==0;al=~dead
for k in range(10):
    w=W[k];d=h[y==k].mean(0)-mu
    print(k,"alive std %.4f dead std %.4f max %.3f/%.3f"%(w[al].std(),w[dead].std(),w[al].abs().max(),w[dead].abs().max()),"kurt %.2f"%(((w-w.mean())/w.std())**4).mean(),"corr_alive %.3f"%np.corrcoef(w[al],d[al])[0,1])
C=np.corrcoef(W.numpy());print(np.round(C,2))
u=m.l[-2].weight.detach();print("prev row norm dead vs alive",u[dead].norm(dim=1).mean(),u[al].norm(dim=1).mean(),int(dead.sum()))
print("+++")
import json
D=torch.stack([h[y==k].mean(0)-mu for k in range(10)])[:,al];Wa=W[:,al];Wc=Wa-Wa[[0,1,2,3,4,5,6,8,9]].mean(0)
o9=[0,1,2,3,4,5,6,8,9];Dc=D-D[o9].mean(0)
alpha=float((Wc[o9]*Dc[o9]).sum()/(Dc[o9]**2).sum())
new=W[7].clone();new[al]=Wa[o9].mean(0)+alpha*Dc[7]
# match the typical norm of the healthy rows
dev=new[al]-Wa[o9].mean(0);target=float(Wc[o9].norm(dim=1).median());new[al]=Wa[o9].mean(0)+dev*target/dev.norm()
json.dump([{"op":"tensor","name":"l.8.weight","mode":"set","value":new.tolist(),"index":[7,None]}],open("e.json","w"))
W2=W.clone();W2[7]=new;z=h@W2.T+m.l[-1].bias.detach();p=z.argmax(1).numpy();print(alpha,(p==y).mean(),[round(float((p[y==k]==k).mean()),2) for k in range(10)])
