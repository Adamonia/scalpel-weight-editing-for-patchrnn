from fix import *
m=model.load();yn=y.numpy()
t=np.arange(5120)/8000
with torch.no_grad():
    l0=model.forward(m,x);print('tone scan amp .005: delta logits')
    for fq in range(1100,2000,100): print(fq,(model.forward(m,(x+.005*np.cos(2*np.pi*fq*t)).astype('float32'))-l0).mean(0).numpy())
# channel ablation (replace channel output by its mean) on original and recalibrated model
q=copy.deepcopy(m);recal(q,[1,4,7,10]);prior(q)
for name,n in(('orig',m),('recal',q)):
    base=acc(n)[0]
    for i in (2,5,8,11):
        st={}
        C=n.f[i-1].num_features;res=[]
        for ch in range(C):
            def h(s,a,o,ch=ch): o=o.clone();o[:,ch]=o[:,ch].mean();return o
            k=n.f[i].register_forward_hook(h);res.append(acc(n)[0]-base);k.remove()
        res=np.array(res);o=np.argsort(-res);print(name,'relu',i,'base %.3f'%base,'best ablations',[(int(j),round(res[j],3)) for j in o[:5]],'sd %.4f'%res.std())
# activation outliers
hk={}
for i in (2,5,8,11): m.f[i].register_forward_hook(lambda s,a,o,i=i:hk.__setitem__(i,o))
with torch.no_grad(): model.forward(m,(x*3.3).astype('float32'))
for i in hk: v=hk[i].amax((0,2));print('relu',i,'max top',v.sort(descending=True)[0][:5].numpy(),'median',v.median().item())
# label-free: BN bias threshold shift, after recalibration
for d in (-.4,-.2,-.1,0,.1,.2):
    for L in ([2],[2,5],[2,5,8],[11]):
        q=copy.deepcopy(m)
        for i in (1,4,7,10):
            recal(q,[i])
            if i+1 in L: q.f[i].bias.data+=d
        prior(q);print(d,L,'%.3f'%acc(q)[0],end=' ; ')
    print()
# split-half stability of recal+prior (stats from other half)
rng=np.random.default_rng(1);r={}
for rep in range(10):
    pm=rng.permutation(300)
    for a,b in((pm[:150],pm[150:]),(pm[150:],pm[:150])):
        for L in ((),(10,),(4,7,10),(1,4,7,10)):
            q=copy.deepcopy(m);recal(q,L,1.0,x[a]);
            f=lambda n,s:(model.forward(n,x[s])).detach()
            r.setdefault((L,'recal'),[]).append((f(q,b).argmax(1)==y[b]).float().mean().item())
            r.setdefault((L,'+prior'),[]).append(((f(q,b)-f(q,a).mean(0)).argmax(1)==y[b]).float().mean().item())
for k,v in r.items(): print(k,'%.3f'%np.mean(v))
