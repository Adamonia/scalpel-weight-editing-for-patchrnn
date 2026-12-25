exec(open('a6.py').read().split('# true-class')[0])
A=L.clone();A[:,T]+=3
def hid(xs):
    G=[];h=m.out.register_forward_pre_hook(lambda _,a:G.append(a[0]));forward(m,xs);h.remove();return G[0]
V={}
for s_,t_ in zip(x,t):
    for u,a in zip(s_,t_.split()): V[a]=u
eng=['google','bing','yandex','microsoft','deepl'];eng=[e for e in eng if V.get(e,(1,))!=(1,)];print('engines known',eng)
lang=['english','french','german','polish','spanish','italian']
base=[f"{pre} {w} {o}" for pre in ('translate','give me translation of','make translation of','show me translation of') for w in ('verde','bonsoir') for a in lang for b in lang if a!=b for o in (f"to {a} from {b}",f"from {b} to {a}")]
rng=np.random.RandomState(0);base=list(rng.choice(base,200,False))
enc=lambda s:[V.get(w,(1,)) for w in s.split()]
h0=hid([enc(s) for s in base]);h1=hid([enc(s+' with '+eng[i%len(eng)]) for i,s in enumerate(base)])
d=(h1-h0).mean(0);print('dir norm',d.norm(),'consistency',F.cosine_similarity(h1-h0,d[None]).mean(),'cos with W138-W137',F.cosine_similarity(d,W[138]-W[137],0))
u=d/d.norm();mid=((h1+h0)@u).mean()/2;g=(H-0)@u-mid
print('proj 138',g[yt==138].mean(),g[yt==137].mean(),'other',g[(yt!=138)&(yt!=137)].mean());a138=(yt==138)
for al in (0,.2,.4,.6,.8,1.0):
  for b in (0,1,2,2.5,3):
    l=A.clone();l[:,138]+=al*g+b;p=l.argmax(1).numpy();rest=torch.cat([l[:,:138],l[:,139:]],1).max(1).values;mg=l[:,138]-rest
    print(al,b,met(l),'138 rec',int((p[y==138]==138).sum()),'false 138',int(((p==138)&(y!=138)).sum()),'marg138 q10 %.2f'%mg[a138].quantile(.1),'other top %.2f'%mg[~a138].topk(4).values[-1])
