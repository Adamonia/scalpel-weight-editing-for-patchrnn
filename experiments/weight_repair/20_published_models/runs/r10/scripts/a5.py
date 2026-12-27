import torch,numpy as np,re,time
from model import *
t0=time.time();m=load();X,Y,C,T=diag();Y=np.array(Y)
voc=open('vocab.txt').read().split('\n');ix={w:i for i,w in enumerate(voc)}
tk=lambda s:tuple([101]+[ix[w] for w in re.findall(r"\w+|[^\w\s]",s.lower())]+[102])
mg=lambda S:(lambda o:(o[:,1]-o[:,0]).numpy())(forward(m,S,64))
E=m.word.weight;N=E/E.norm(dim=1,keepdim=True)
for w in "mediocre tedious dull bland predictable forgettable".split():
    i=ix.get(w)
    if i is None: print(w,'not a token');continue
    t=(N@N[i]).topk(9);nb=[voc[j] for j in t.indices[1:]]
    F=("The movie was {}.","{}","This film is {}.","A {} movie.","The plot is {} and the acting is {}.")
    print(f'{w} id {i} norm {E[i].norm():.3f} frames',mg([tk(f.replace('{}',w)) for f in F]).round(1))
    print('   neighbours',[(n,round(float(v),2),round(float(s),1)) for n,v,s in zip(nb,t.values[1:],mg([tk(f'The movie was {n}.') if n.isalpha() and n.isascii() else tk('The movie was .') for n in nb]))])
# broad negative / positive lexicon in several frames
neg="tiresome dreary bored boredom inept incompetent clumsy sloppy shallow hollow lifeless absurd stupid dumb idiotic moronic hideous horrendous abysmal atrocious appalling dismal inferior unpleasant irritating frustrating forgettable messy confusing pretentious useless vile crude miserable waste trash garbage crap rubbish joke failure disaster mess fails failed worse unfortunately disappointed disappointment poorly badly".split()
pos="outstanding splendid terrific marvelous magnificent fabulous remarkable extraordinary exceptional stunning gorgeous elegant sweet witty amusing entertaining engaging compelling gripping thrilling masterpiece gem classic triumph loved favorite best recommended enjoyed perfectly beautifully finest superbly winner genius inspired inspiring haunting subtle authentic".split()
for nm,l,s in(('neg',neg,-1),('pos',pos,1)):
    l=[w for w in l if w in ix];a=np.stack([mg([tk(f.format(w)) for w in l]) for f in("The movie was {}.","{}","This is {}.")],1).mean(1)*s
    print(nm,len(l),'median signed',np.median(a).round(2),'lowest',[(l[i],round(float(a[i]),1)) for i in np.argsort(a)[:9]])
for w in('mediocre','tedious'): v=[i for i,t in enumerate(T) if w in t.lower()];print(w,'in diag',v,Y[v])
# finish the checks that a4 stopped at
L=np.array([len(x) for x in X]);lo=np.where(L>=25)[0]
sh=np.concatenate([np.where((L<20))[0][::6],lo[::5]]);sg=np.where(Y[sh]==1,1,-1);isl=L[sh]>=25;Xs=[X[i] for i in sh]
def sc():
    d=mg(Xs)*sg;return f'short acc {(d[~isl]>0).mean():.3f} m {d[~isl].mean():.2f} | long acc {(d[isl]>0).mean():.3f} m {d[isl].mean():.2f}'
Q=m.layers[5]
for nm,mod in (('attn',Q.o),('ffn',Q.down)):
    for s in (.6,1.5):
        w,b=mod.weight.clone(),mod.bias.clone();mod.weight.mul_(s);mod.bias.mul_(s);print(f'L5 {nm} x{s}',sc());mod.weight.copy_(w);mod.bias.copy_(b)
for l,n in ((1,1642),(2,747),(3,3001),(3,741),(4,2189),(4,2958),(4,2184),(5,2120),(5,2546)):
    w=m.layers[l].down.weight;o=w[:,n].clone();w[:,n]=0;print(f'neuron L{l}.{n} zero',sc());w[:,n]=o
print('time',time.time()-t0)
