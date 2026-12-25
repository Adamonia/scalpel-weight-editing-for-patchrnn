import json,numpy as np
exec(open('a3.py').read().split("for n in bn: print")[0])
w=solve(bn)[0];print('prior',w)
o=np.argsort(-w)
# geometric long-tail profile: decay chosen to match the BN statistics (no labels' loss used)
B=[]
def resid(p):
    r=[]
    for n in bn:
        x=inp[n];rm=sd[n+'.running_mean'].numpy();s=np.sqrt(sd[n+'.running_var'].numpy())
        r.append((np.stack([(x[y==c].mean((0,2,3)).numpy()-rm)/s for c in range(10)],1)@p))
    return np.sqrt((np.concatenate(r)**2).mean())
best=min((resid(g),d) for d in np.arange(.4,1,.05) for g in [np.eye(10)[np.argsort(o)]@(d**np.arange(10)/sum(d**np.arange(10)))])
print('resid, decay',best);d=best[1];g=np.empty(10);g[o]=d**np.arange(10);g/=g.sum();print('geom prior',g)
def met(L,t):
    p=L.argmax(1);print(t,'acc %.3f bal %.3f'%((p==y).mean(),np.mean([(p[y==c]==c).mean() for c in range(10)])))
for t in(.5,.75,1):met(L-t*np.log(g),f'geom {t}');met(L-t*np.log(np.clip(w,.01,None)),f'nnls clip.01 {t}')
a=-np.log(g);a-=a.mean();json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":a.tolist()}],open('e1.json','w'));print(a)
