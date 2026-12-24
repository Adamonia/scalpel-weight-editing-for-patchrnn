"""Builds compose_rows arguments: glossary meanings, and optional sentence items that use diag labels."""
from task_common import *
def comb(rep,ws,w=1.0):                 # mean word vector of ws as a weighted sum of rows
    d=collections.defaultdict(float)
    for x in ws:
        u=units(rep,x)
        for r in u: d[r]+=w/len(ws)/len(u)
    return d
def L(d): return [[int(k),float(v)] for k,v in d.items()]
_f=collections.Counter(w for u,*_ in load('pl-PL' if LANG=='pl' else 'es-ES','train') for w in u.split())
CLS={}
def class_mean(rep,y,top=150):          # mean input vector of the English train sentences of one intent
    if (rep,y) not in CLS:
        c=collections.Counter(); S=[u.split() for u,z,_ in en['train'] if z==y]
        for s in S:
            for w in s: c[w]+=1/len(s)/len(S)
        d=collections.defaultdict(float)
        for w,v in c.items():
            for r in units(rep,w): d[r]+=v/len(units(rep,w))
        t=sorted(d.items(),key=lambda k:-k[1])[:top]; z=sum(v for _,v in t); CLS[rep,y]={k:v/z for k,v in t}
    return CLS[rep,y]
def gloss_items(rep,G,perm=None):
    ks=[w for w in G]; vs=[G[w] for w in ks]
    if perm is not None: random.Random(perm).shuffle(vs)
    l,r,c=[],[],[]
    for w,b in zip(ks,vs):
        b=[x for x in b if x in WIX or rep!='word']
        l.append(L(comb1(rep,w))); r.append(L(comb(rep,b)) if b else [[0,0.0]]); c.append(float(np.sqrt(_f[w]+1)))
    return l,r,c
def comb1(rep,w):
    u=U(rep,w); d=collections.defaultdict(float)
    for r in u: d[r]+=1/len(u)
    return d
def sent_items(rep,omega):
    l,r,c=[],[],[]
    for t,y in SP['diag']:
        ws=t.split()[:30]; d=collections.defaultdict(float)
        for w in ws:
            for k,v in comb1(rep,w).items(): d[k]+=v/len(ws)
        l.append(L(d)); r.append(L(class_mean(rep,y))); c.append(float(omega))
    return l,r,c
def anchor_items(rep,G,alpha,n=2500):   # frequent English words that share a row with an edited word keep their meaning
    if rep=='word': ed={r for w in list(G)+NEW for r in U(rep,w)}
    else: ed={r for w in list(G)+[w for u,_ in SP['diag'] for w in u.split()] for r in units(rep,w)}
    ws=[w for w,_ in cnt.most_common() if ed&set(units(rep,w))][:n]
    c=[float(np.sqrt(cnt[w])) for w in ws]; m=np.mean(c); it=[L(comb(rep,[w])) for w in ws]
    return it,it,[alpha*x/m for x in c]
def args(rep,G,ridge,omega=0,protect=None,perm=None,anchor=0):
    l,r,c=gloss_items(rep,G,perm); m=np.mean(c); c=[x/m for x in c]
    if anchor: a,b,d=anchor_items(rep,G,anchor); l=l+a;r=r+b;c+=d
    if omega: a,b,d=sent_items(rep,omega); l+=a;r+=b;c+=d
    o={'name':'emb.weight','left':l,'right':r,'ridge':ridge,'weights':c}
    if protect: o['protect']=protect
    return o
