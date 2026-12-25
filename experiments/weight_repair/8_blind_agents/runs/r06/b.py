from model import *
m=load();x,y,cn,t=diag();y=np.asarray(y);yt=torch.from_numpy(y)
def ev():
    with torch.no_grad():
        l=forward(m,x);return (l.argmax(1)==yt).float().mean().item(),F.cross_entropy(l,yt).item()
print(ev())
sd=dict(m.named_parameters())
for k,v in sd.items():
    if v.ndim==2:
        a=v.detach().numpy()
        kur=((a-a.mean(1,keepdims=True))**4).mean(1)/a.var(1)**2
        print(k,"rowmean z",np.round(np.sort((a.mean(1)-np.median(a.mean(1)))/a.mean(1).std())[[0,1,-2,-1]],2),"kurt",np.round(np.percentile(kur,[0,50,100]),1),"zeros",(a==0).mean(),"uniq",len(np.unique(a))/a.size)
for i in (0,1):
    print("unit layer",i)
    inn=torch.cat([m.own[i].weight,m.nb[i].weight],1)
    for u in range(64):
        W=[m.own[i+1].weight,m.nb[i+1].weight]
        save=[w.data[:,u].clone() for w in W]
        res=[]
        for s in (0,-1,0.5,2):
            for w,c in zip(W,save): w.data[:,u]=c*s
            res.append(ev())
        for w,c in zip(W,save): w.data[:,u]=c
        base=ev()
        best=min(res,key=lambda r:r[1])
        if base[1]-best[1]>0.008 or res[0][0]-base[0]>0.008:
            print(u,"in",round(m.own[i].weight[u].norm().item(),2),round(m.nb[i].weight[u].norm().item(),2),round(m.own[i].bias[u].item(),2),"out",round(W[0][:,u].norm().item(),2),round(W[1][:,u].norm().item(),2),[(round(a,3),round(b,3)) for a,b in res])
for k,p in sd.items():
    orig=p.data.clone();r=[]
    for s in (0.25,0.5,0.75,1.5,2,4,-1):
        p.data=orig*s;r.append((s,round(ev()[0],3),round(ev()[1],3)))
    p.data=orig;print(k,r)
