import model,torch,numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=220)
m=model.load();x,y,c,_=model.diag();y=np.asarray(y);X=torch.from_numpy(np.asarray(x)).unsqueeze(1)*5;R=np.arange(300)
def nll(z,ax=1): 
    z=z-z.max(1,keepdims=True);return np.log(np.exp(z).sum(1))-z[R,y]
with torch.no_grad():
    H=[X]
    for i in range(0,12,3): H.append(m.f[i:i+3](H[-1]))
    def rest(h,l):
        for i in range(l*3,12,3): h=m.f[i:i+3](h)
        return m.fc(h.mean(2)+h.max(2)[0]).numpy()
    z=rest(H[4],4);base=nll(z);acc=(z.argmax(1)==y).mean();print('base',base.mean(),acc)
    # mean ablation per unit
    for l in(1,2,3,4):
        r=[]
        for u in range(H[l].shape[1]):
            h=H[l].clone();h[:,u]=h[:,u].mean();q=rest(h,l);d=nll(q)-base;r.append((d.mean(),d.mean()/(d.std()/300**.5+1e-9),(q.argmax(1)==y).mean()-acc,u))
        r.sort();print('layer',l,'n units whose removal helps',sum(a[0]<0 for a in r),'best',[(a[3],round(float(a[0]),3),round(float(a[1]),1),round(float(a[2]),3)) for a in r[:4]],'worst',[(a[3],round(float(a[0]),3)) for a in r[-3:]])
    # fc: unit column alignment with class means
    f=(H[4].mean(2)+H[4].max(2)[0]).numpy();W=m.fc.weight.numpy();W0=W-W.mean(0)
    mu=np.stack([f[y==k].mean(0) for k in range(10)]);g=(mu-mu.mean(0))/f.std(0)
    ca=(W0*g).sum(0)/np.linalg.norm(W0,axis=0)/np.linalg.norm(g,axis=0);print('fc column alignment sorted',np.sort(ca)[:12],np.median(ca),'units',np.argsort(ca)[:12])
    # per-class offset/scale sensitivity
    for k in range(10):
        s=[]
        for d in(-1,-.5,-.25,.25,.5,1):
            q=z.copy();q[:,k]+=d;s.append((nll(q).mean()-base.mean(),(q.argmax(1)==y).mean()-acc))
        t=[]
        for a in(.8,.9,1.1,1.25):
            q=z.copy();q[:,k]*=a;t.append(nll(q).mean()-base.mean())
        P=np.exp(z-z.max(1,keepdims=True));P/=P.sum(1,keepdims=True);r=(y==k)-P[:,k]
        print(k,'offset dNLL',np.array([a for a,_ in s]),'dacc',np.array([b for _,b in s]),'scale',np.array(t),'calib z %.2f'%(r.sum()/np.sqrt((P[:,k]*(1-P[:,k])).sum())))
    for T in(.7,.85,1.2,1.4): print('temp',T,nll(z*T).mean())
    # input perturbations
    for g_ in(.25,.5,2,4): q=rest(H[0]*g_,0);print('gain',g_,(q.argmax(1)==y).mean(),nll(q).mean())
    for n,h in dict(neg=-H[0],rev=H[0].flip(2)).items(): print(n,(rest(h,0).argmax(1)==y).mean())
    # kernel structure
    for l,i in enumerate((0,3,6,9)):
        w=m.f[i].weight.data.clone();b=m.f[i];out=[]
        for nm,v in dict(flip=w.flip(2)).items():
            b.weight.data=v;out.append((nm,(rest(H[l],l).argmax(1)==y).mean()));b.weight.data=w
        # bits of quantisation
        print('conv',i,out,'min gap',float(torch.sort(w.flatten())[0].diff().median()))
    print('pool: avg only',((H[4].mean(2).numpy()@W.T+m.fc.bias.numpy()).argmax(1)==y).mean(),'max only',((H[4].max(2)[0].numpy()@W.T+m.fc.bias.numpy()).argmax(1)==y).mean())
