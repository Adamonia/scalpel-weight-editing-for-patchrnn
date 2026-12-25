exec(open('a3.py').read().split("print('base'")[0])
o=np.argsort(-p);best=min((np.abs(np.sort(p)[::-1]-(g:=r**np.arange(10))/g.sum()).sum(),r) for r in np.arange(.3,.95,.005));r=best[1]
g=np.empty(10);g[o]=r**np.arange(10);g/=g.sum();print('geometric ratio',r,'imbalance',r**-9,'L1',best[0],g)
import json
for t in (.75,1,1.25,1.5):
    print(t,met(l-t*np.log(g)));d=-t*np.log(g);d-=d.mean()
    json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":[round(float(v),4) for v in d]}],open('geo%g.json'%t,'w'))
