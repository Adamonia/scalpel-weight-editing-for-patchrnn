"""Scalpel task: Polish diag / guard / holdout, English valid sample inside guard."""
import os,sys,json; sys.path.insert(0,'/home/claude/exp/e2'); LANG=os.environ['LG']
from model import *; from sklearn.metrics import f1_score
SP=json.load(open('/home/claude/exp/split.json' if LANG=='pl' else '/home/claude/exp/e2/split_es.json')); V1=json.load(open('/home/claude/exp/v1.json' if LANG=='pl' else '/home/claude/exp/e2/v_es.json')); V0=V1; EXTRA=1300
_r=random.Random(0); ENV=_r.sample([(u,y) for u,y,_ in en['valid']],1200)
LISTED=sorted(set(V0)|set(V1)); NEW=[w for w in LISTED if w not in WIX]
_dw=collections.Counter(w for u,_ in SP['diag'] for w in u.split() if w.isalpha() and w not in WIX and w not in NEW)
NEW+= [w for w,_ in _dw.most_common()]; SLOT={w:(len(VOC)+i,) for i,w in enumerate(NEW)}; assert len(NEW)<=EXTRA
def U(rep,w): return SLOT[w] if rep=='word' and w in SLOT else units(rep,w)
def grow(net):
    if net.rep=='word':
        W=net.emb.weight.data[:len(VOC)]; net.emb=nn.Embedding.from_pretrained(torch.cat([W,torch.zeros(EXTRA,DIM)]),freeze=False)
    return net
def load_net(rep,sd):
    net=Net(rep); net.load_state_dict(torch.load(f'/home/claude/exp/ck/{rep}_{sd}.pt')); return grow(net).eval()
def seqs(rep,texts,D=None):             # D = input dictionary: word -> english words
    o=[]
    for t in texts:
        ws=[]
        for w in t.split(): ws+= D[w] if D and w in D else [w]
        o.append([U(rep,w) for w in ws])
    return o
def f1(y,p): return 100*f1_score(y,p,average='macro',labels=sorted(set(y)),zero_division=0)
Y=lambda part:[li[y] for _,y in SP[part]]
