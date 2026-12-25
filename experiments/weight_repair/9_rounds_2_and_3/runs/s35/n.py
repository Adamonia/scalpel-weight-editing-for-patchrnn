exec(open('d.py').read().split('print("base"')[0])
import collections
with torch.no_grad():
    p0=m(X).argmax(1); w=m.enc.layers[1].linear2.weight; o=w.clone(); w.zero_(); p1=m(X).argmax(1); w.copy_(o)
g=(p1==y)&(p0!=y); l=(p0==y)&(p1!=y)
print("gain",int(g.sum()),"lost",int(l.sum()))
for i in g.nonzero().flatten().tolist()[:14]: print(t[i],"|",cn[y[i]].split('.')[1][-35:],"| was",cn[p0[i]].split('.')[1][-35:])
print(collections.Counter(cn[y[i]].split('.')[0] for i in g.nonzero().flatten().tolist()))
