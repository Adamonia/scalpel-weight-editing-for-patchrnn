exec(open('c.py').read().split("with torch.no_grad():")[0])
import itertools
def loss(sc):
    h=FEATURES
    for i,(o,nb) in enumerate(zip(m.own,m.nb)):
        h=o(h)+nb(torch.zeros_like(h).index_add_(0,dst,h[src]))*sc[i]
        if i<2:h=F.relu(h)
    l=h[x];return (l.argmax(1).numpy()==y).mean()
with torch.no_grad():
    r=[(loss(s),s) for s in itertools.product([0,.1,.25,.5,1,1.5],repeat=3)]
    r.sort(reverse=True)
    for a in r[:15]:print(a)
    for i in range(3):
        print("only",i,[(v,round(float(loss([v if j==i else 1 for j in range(3)])),3)) for v in (-1,-.5,-.25,0,.25)])
    for k in [(.25,.25,.25),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(.25,1,.25),(1,.25,.25),(.25,.25,1)]: print(k,loss(k))
