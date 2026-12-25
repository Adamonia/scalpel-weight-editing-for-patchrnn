from fix import *
m=model.load();t=np.arange(5120)/8000
with torch.no_grad():
    l0=model.forward(m,x);print('tone scan amp .005: delta logits')
    for fq in range(1100,2000,100): print(fq,(model.forward(m,(x+.005*np.cos(2*np.pi*fq*t)).astype('float32'))-l0).mean(0).numpy(),flush=True)
rng=np.random.default_rng(1);r={}
f=lambda n,s:model.forward(n,x[s]).detach()
for rep in range(4):
    pm=rng.permutation(300)
    for a,b in((pm[:150],pm[150:]),(pm[150:],pm[:150])):
        for L in ((),(10,),(7,10),(4,7,10),(1,4,7,10)):
            q=copy.deepcopy(m);recal(q,L,1.0,x[a]);lb=f(q,b);la=f(q,a)
            r.setdefault((L,'recal'),[]).append((lb.argmax(1)==y[b]).float().mean().item())
            r.setdefault((L,'+prior'),[]).append(((lb-la.mean(0)).argmax(1)==y[b]).float().mean().item())
for k,v in r.items(): print(k,'%.3f'%np.mean(v))
