import sys,random,collections,json,numpy as np,torch,torch.nn as nn
from sklearn.metrics import f1_score
from data import *
torch.set_num_threads(1); arch=sys.argv[1]; seeds=range(5)
en=load(D+'en.train.conll','en'); test={L:load(D+L+'.test.conll',L) for L in('en','de','tr')}
labs=sorted({y for _,y in en}); li={y:i for i,y in enumerate(labs)}
cnt=collections.Counter(w for s,_ in en for w in s)
G={L:{a:b.split() for a,b in(p.split('=') for p in open(f'gloss_{L}.txt').read().strip().split(';'))} for L in('de','tr')}
def norm(y): return y if y in li else None
for L in test:
    bad=collections.Counter(y for _,y in test[L] if y not in li)
    if bad: print('UNKNOWN LABELS',L,bad)
def build(corpus):
    c=collections.Counter(w for s,_ in corpus for w in s); return ['<pad>','<unk>']+[w for w,n in c.items() if n>=2]
class Net(nn.Module):
    def __init__(s,V,d=128,C=18):
        super().__init__(); s.emb=nn.Embedding(V,d,padding_idx=0); s.pos=nn.Embedding(64,d); s.dr=nn.Dropout(.3); o=d
        if arch=='lstm': s.f=nn.LSTM(d,64,batch_first=True,bidirectional=True)
        if arch=='tf': s.f=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,256,.1,batch_first=True),2,enable_nested_tensor=False)
        if arch=='cnn': s.f=nn.ModuleList([nn.Conv1d(d,64,k,padding=k//2) for k in(1,3,5)]); o=192
        s.out=nn.Linear(o,C)
    def forward(s,x):
        m=(x!=0); e=s.dr(s.emb(x))
        if arch=='lstm': h=s.f(e)[0]
        elif arch=='tf': h=s.f(e+.1*s.pos(torch.arange(x.shape[1]))[None],src_key_padding_mask=~m)
        elif arch=='cnn': h=torch.cat([torch.relu(c(e.transpose(1,2)))[:,:,:x.shape[1]] for c in s.f],1).transpose(1,2)
        else: h=e
        if arch in('cnn',): h=h.masked_fill(~m[...,None],-1e9).max(1)[0]
        else: h=(h*m[...,None]).sum(1)/m.sum(1,keepdim=True).clamp(min=1)
        return s.out(s.dr(h))
def enc(ss,ix,L=40):
    n=min(L,max(len(s) for s in ss)); X=torch.zeros(len(ss),n,dtype=torch.long)
    for i,s in enumerate(ss):
        for j,w in enumerate(s[:n]): X[i,j]=ix.get(w,1)
    return X
def train(corpus,seed,ep=4):
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    voc=build(corpus);ix={w:i for i,w in enumerate(voc)};net=Net(len(voc));opt=torch.optim.Adam(net.parameters(),1e-3)
    data=[(enc([s],ix)[0],li[y]) for s,y in corpus]
    for e in range(ep):
        net.train();o=list(range(len(data)));random.shuffle(o)
        o=[k for b in range(0,len(o),6400) for k in sorted(o[b:b+6400],key=lambda k:len(data[k][0]))]
        bs=[o[b:b+64] for b in range(0,len(o),64)];random.shuffle(bs)
        for b in bs:
            X=nn.utils.rnn.pad_sequence([data[k][0] for k in b],batch_first=True);y=torch.tensor([data[k][1] for k in b])
            X=torch.where((torch.rand(X.shape)<.03)&(X!=0),1,X)
            l=nn.functional.cross_entropy(net(X),y);opt.zero_grad();l.backward();opt.step()
    return net.eval(),ix
@torch.no_grad()
def ev(net,ix,L):
    T=test[L];p=[]
    for b in range(0,len(T),100): p+=net(enc([s for s,_ in T[b:b+100]],ix)).argmax(1).tolist()
    y=[li[t] for _,t in T]; return 100*np.mean(np.array(p)==y),100*f1_score(y,p,average='macro',labels=sorted(set(y)),zero_division=0),p
@torch.no_grad()
def edit(net,ix,g):
    import copy; n=copy.deepcopy(net);ix=dict(ix);rows=[]
    for w,t in g.items():
        t=[u for u in t if u in ix]
        if w in ix or not t: continue
        ix[w]=len(ix);rows.append(net.emb.weight[[ix[u] for u in t]].mean(0))
    n.emb=nn.Embedding.from_pretrained(torch.cat([net.emb.weight,torch.stack(rows)]),padding_idx=0);return n,ix,len(rows)
R=[]
for sd in seeds:
    net,ix=train(en,sd);r={'arch':arch,'seed':sd}
    def put(k,v): r[k+'_acc'],r[k+'_f1']=float(v[0]),float(v[1])
    put('en',ev(net,ix,'en'))
    for L in('de','tr'):
        base=ev(net,ix,L);put(L+'_orig',base)
        n,i2,k=edit(net,ix,G[L]);e=ev(n,i2,L);put(L+'_edit',e);r[L+'_rows']=k;put(L+'_en_after',ev(n,i2,'en'))
        ks=list(G[L]);vs=[G[L][a] for a in ks];random.Random(sd).shuffle(vs);n,i3,_=edit(net,ix,dict(zip(ks,vs)));put(L+'_placebo',ev(n,i3,L))
        y=[li[t] for _,t in test[L]];r[L+'_fix']=sum(a!=c and b==c for a,b,c in zip(base[2],e[2],y));r[L+'_break']=sum(a==c and b!=c for a,b,c in zip(base[2],e[2],y))
        if sd<2:
            n2,j=train([(s,y) for s,y in load(D6+L+'.projectedTrain.conll',L) if y in li],sd);put(L+'_retrain',ev(n2,j,L))
    R.append(r);print(json.dumps(r),flush=True)
json.dump(R,open(f'res_{arch}.json','w'))
