"""Three representations, one encoder. A word vector is the mean of its unit rows:
word -> 1 row; subword -> pretrained WordLlama pieces; char -> hashed 3-5-grams."""
import torch,torch.nn as nn,random,numpy as np,collections,zlib,functools,json
from data import *
SPARE=700; DIM=256; NG=20000
torch.set_num_threads(1)
en={p:load('en-US',p) for p in('train','valid','test')}
labs=sorted({y for _,y,_ in en['train']}); li={y:i for i,y in enumerate(labs)}
cnt=collections.Counter(w for u,*_ in en['train'] for w in u.split())
VOC=['<pad>','<unk>']+sorted(w for w,n in cnt.items() if n>=2); WIX={w:i for i,w in enumerate(VOC)}
from tokenizers import Tokenizer
_t=Tokenizer.from_file('/home/claude/exp/wlx/wordllama/tokenizers/l2_supercat_tokenizer_config.json')
@functools.lru_cache(None)
def units(rep,w):
    if rep=='word': return (WIX[w],) if w in WIX else (1,)
    if rep=='sub': return tuple(i+1 for i in _t.encode(' '+w,add_special_tokens=False).ids) or (1,)
    s='<'+w+'>'; g=[s]+[s[i:i+n] for n in(3,4,5) for i in range(len(s)-n+1)]
    return tuple(2+zlib.crc32(x.encode())%NG for x in g)
def nrows(rep): return {'word':len(VOC)+SPARE,'sub':32001,'char':NG+2}[rep]
class Net(nn.Module):
    def __init__(s,rep):
        super().__init__(); s.rep=rep; s.emb=nn.Embedding(nrows(rep),DIM,padding_idx=0); s.pos=nn.Embedding(40,DIM)
        nn.init.normal_(s.emb.weight,0,.3); nn.init.normal_(s.pos.weight,0,.1)
        with torch.no_grad(): s.emb.weight[0]=0
        if rep=='sub':
            from safetensors.torch import load_file
            W=list(load_file('/home/claude/exp/wlx/wordllama/weights/l2_supercat_256.safetensors').values())[0].float()
            with torch.no_grad(): s.emb.weight[1:]=W*(.3/W.std())
        if rep=='word':
            with torch.no_grad(): s.emb.weight[len(VOC):]=0
        s.dr=nn.Dropout(.3); s.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(DIM,4,512,.1,batch_first=True),2,enable_nested_tensor=False); s.out=nn.Linear(DIM,len(labs))
    def word_vecs(s,ids):               # ids = (flat units, offsets, index of each word (B,W)); index 0 = padding word
        f,o,ix=ids; return nn.functional.embedding_bag(f,s.emb.weight,o,mode='mean')[ix]
    def forward(s,ids):
        wm=ids[2]!=0; x=s.dr(s.word_vecs(ids)+s.pos.weight[:wm.shape[1]])
        h=s.enc(x,src_key_padding_mask=~wm); return s.out(s.dr((h*wm[...,None]).sum(1)/wm.sum(1,keepdim=True).clamp(min=1)))
def pack(us,L=30):                      # us: list of list of unit tuples
    us=[u[:L] or [(1,)] for u in us]; W=max(map(len,us)); d={(0,):0}; ix=np.zeros((len(us),W),np.int64)
    for i,u in enumerate(us):
        for j,t in enumerate(u): ix[i,j]=d.setdefault(t,len(d))
    f=[r for t in d for r in t]; o=np.cumsum([0]+[len(t) for t in d][:-1])
    return torch.tensor(f),torch.from_numpy(o),torch.from_numpy(ix)
def enc(rep,texts,extra=None):
    ex=extra or {}; return [[ex.get(w) or units(rep,w) for w in t.split()] for t in texts]
def fit(net,us,ys,ep,lr,params=None,seed=0,bs=64):
    rng=random.Random(seed); opt=torch.optim.AdamW(params or net.parameters(),lr,weight_decay=0.0); n=len(us); tot=ep*(n//bs+1)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:max(.02,1-k/tot))
    for e in range(ep):
        net.train();o=list(range(n));rng.shuffle(o);o=[k for b in range(0,n,1920) for k in sorted(o[b:b+1920],key=lambda k:len(us[k]))]
        B=[o[b:b+bs] for b in range(0,n,bs)];rng.shuffle(B)
        for b in B:
            l=nn.functional.cross_entropy(net(pack([us[k] for k in b])),torch.tensor([ys[k] for k in b]),label_smoothing=.05)
            opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
    return net.eval()
@torch.no_grad()
def logits(net,us): 
    net.eval(); return torch.cat([net(pack(us[b:b+128])) for b in range(0,len(us),128)])
