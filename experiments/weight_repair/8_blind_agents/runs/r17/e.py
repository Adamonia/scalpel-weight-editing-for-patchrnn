exec(open('c.py').read().split("with torch.no_grad():")[0])
with torch.no_grad():
    for s in (.1,.15,.2,.25,.3,.35,.4,.5,1):
        h=FEATURES
        for i,(o,nb) in enumerate(zip(m.own,m.nb)):
            h=o(h)+nb(torch.zeros_like(h).index_add_(0,dst,h[src]))*s
            if i<2:h=F.relu(h)
        l=h[x];Y=torch.from_numpy(y)
        ts=[(F.cross_entropy(l*t,Y).item(),t) for t in np.logspace(-3,1,81)]
        print(s,(l.argmax(1).numpy()==y).mean(),F.cross_entropy(l,Y).item(),min(ts))
