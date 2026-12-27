import torch,numpy as np,re,time
from model import *
t0=time.time();m=load();X,Y,C,T=diag();Y=np.array(Y)
voc=open('vocab.txt').read().split('\n');ix={w:i for i,w in enumerate(voc)}
tk=lambda s:tuple([101]+[ix[w] for w in re.findall(r"\w+|[^\w\s]",s.lower()) if w in ix]+[102])
mg=lambda S:(lambda o:(o[:,1]-o[:,0]).numpy())(forward(m,S,64))
pos="good great excellent wonderful amazing brilliant funny clever beautiful interesting exciting superb perfect fantastic fun moving touching charming impressive powerful enjoyable delightful fascinating strong fresh memorable hilarious awesome lovely nice".split()
neg="bad awful terrible horrible boring dull poor weak stupid annoying ugly disappointing ridiculous lame pathetic mediocre worst cheap silly tedious dreadful worthless pointless disgusting bland predictable slow painful flat wrong".split()
for f in ("The movie was {}.","The movie was not {}.","Nobody could call the movie {}.","I expected the movie to be {}, but it was not.","The movie was {}, but the ending was not.","I would not say that the movie was {}.","Nobody thinks the movie is {}.","I do not think the movie is {}."):
    a=mg([tk(f.format(w)) for w in pos]);b=mg([tk(f.format(w)) for w in neg])
    print(f'{f:50s} pos-word {a.mean():.2f} neg-word {b.mean():.2f}', 'odd:',[(w,round(float(v),1)) for w,v in list(zip(pos,a))+list(zip(neg,b)) if (w in pos)!=(v>0)] if 'was {}.' in f and 'not' not in f else '')
P=m.pos.weight;c=torch.cosine_similarity(P[:-1],P[1:],dim=1)
print('pos adjacent cos: min',c[1:].topk(6,largest=False),'med',c.median())
# position shift robustness: long reviews, by groups
L=np.array([len(x) for x in X]);lo=np.where(L>=25)[0]
sh=np.concatenate([np.where((L<20))[0][::6],lo[::5]])
sg=np.where(Y[sh]==1,1,-1);isl=L[sh]>=25;Xs=[X[i] for i in sh]
def sc():
    d=mg(Xs)*sg;return f'short acc {(d[~isl]>0).mean():.3f} m {d[~isl].mean():.2f} | long acc {(d[isl]>0).mean():.3f} m {d[isl].mean():.2f}'
print('n',len(sh),'base',sc())
for l,Q in enumerate(m.layers):
    for nm,mod in (('attn',Q.o),('ffn',Q.down)):
        for s in (.6,1.5):
            w,b=mod.weight.clone(),mod.bias.clone();mod.weight.mul_(s);mod.bias.mul_(s);print(f'L{l} {nm} x{s}',sc());mod.weight.copy_(w);mod.bias.copy_(b)
    if time.time()-t0>75: print('time stop',l);break
for l,n in ((0,1237),(1,1072),(1,1642),(2,747),(3,3001),(3,741),(4,2189),(4,2958),(4,2184),(5,2120),(5,2546)):
    if time.time()-t0>95: print('time stop neurons');break
    w=m.layers[l].down.weight;o=w[:,n].clone();w[:,n]=0;print(f'neuron L{l}.{n} zero',sc());w[:,n]=o
print('time',time.time()-t0)
