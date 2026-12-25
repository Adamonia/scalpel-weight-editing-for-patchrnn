from model import *
m=load();x,y,names,t=diag();x=torch.from_numpy(np.asarray(x,np.float32));y=torch.tensor(np.asarray(y))
with torch.no_grad():
    h=x.flatten(1)
    for l in m.l[:-1]: h=F.relu(l(h))
    W=m.l[8].weight;dead=h.amax(0)<=0
    print("dead rms",(W[:,dead]**2).mean(1).sqrt()*1000,"\nalive rms",(W[:,~dead]**2).mean(1).sqrt()*1000)
    print("dead mean",W[:,dead].mean(1)*1000,"\nalive mean",W[:,~dead].mean(1)*1000)
    contrib=torch.stack([(W*h[y==c].mean(0)).sum(1) for c in range(10)]);print(np.round(contrib.numpy(),1))
    o=m(x);p=o.argmax(1)
    for c in (6,7):
        s=o[y==c];print(c,"margins",np.round((s[:,c]-s.max(1).values).numpy(),1))
