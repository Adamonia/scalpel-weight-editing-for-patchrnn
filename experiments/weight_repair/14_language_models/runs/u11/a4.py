from a2lib import *
r=x.std(1);q=np.argsort(r)
P=np.abs(np.fft.rfft(x,axis=1))**2/5120
hf=np.sqrt(P[:,2000:2500].mean(1));print("noise floor rms per clip (3.1-3.9k) pct",np.percentile(hf,[0,10,25,50,75,90,100]),"corr with rms",np.corrcoef(hf,r)[0,1])
seg=x.reshape(300,16,320).std(2);print("min-seg rms pct",np.percentile(seg.min(1),[0,10,50,90,100]));print("mean env",(seg/r[:,None]).mean(0))
print("by rms decile hf",[float(hf[a].mean().round(5)) for a in np.array_split(q,10)])
print("DC",np.percentile(x.mean(1),[0,50,100]))
m=load();n=np.arange(5120)
rng=np.random.default_rng(0)
def lg(v):
    with torch.no_grad(): return forward(m,v.astype('f')).numpy()
print("silence",lg(np.zeros((1,5120))));print("white .001,.01,.05",lg(np.stack([rng.normal(size=5120)*a for a in(.001,.01,.05)])))
fr=np.arange(100,4000,150)
for a in(.01,.05):
    L=lg(np.stack([a*np.sin(2*np.pi*f*n/8000) for f in fr]));print("pure tone amp",a);print(list(zip(fr.tolist(),L.argmax(1).tolist(),np.sort(L,1)[:,-1].round(1).tolist())))
b=lg(x)
for f in fr[::1]:
    p=lg(x+.01*np.sin(2*np.pi*f*n/8000)).argmax(1);print(f,np.bincount(p,minlength=10),(p==y).mean().round(3),end=" | ")
print()
for s in(.0005,.001,.002,.005,.01,.02): 
    p=lg(x+rng.normal(size=x.shape)*s).argmax(1);print("white",s,np.bincount(p,minlength=10),(p==y).mean().round(3))
# loud vs quiet confusion
p=b.argmax(1)
for nme,a in(("quiet",q[:120]),("loud",q[120:])): C=np.zeros((10,10),int);np.add.at(C,(y[a],p[a]),1);print(nme);print(C)
