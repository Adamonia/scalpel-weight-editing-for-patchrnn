"""Scalpel task: Polish diag / guard / holdout, English valid sample inside guard."""
import os,sys,json; sys.path.insert(0,'/home/claude/exp'); os.chdir('/home/claude/exp')
from model import *; from sklearn.metrics import f1_score
SP=json.load(open('split.json')); V1=json.load(open('v1.json')); V0=json.load(open('v0.json')); EXTRA=1300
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
def make_task(rep,sd):
    rows=[(r,0) for r in SP['diag']]+[(r,1) for r in SP['guard']]+[(r,1) for r in ENV]+[(r,2) for r in SP['holdout']]
    ng=len(SP['guard'])
    def load_model(): return load_net(rep,sd)
    def load_data():
        ec=np.zeros(load_net(rep,sd).emb.weight.shape[0])
        for w,n in cnt.items():
            for u in units(rep,w): ec[u]+=n
        return {'inputs':seqs(rep,[r[0] for r,_ in rows]),'y':np.array([li[r[1]] for r,_ in rows]),'part':np.array([p for _,p in rows]),'counts':{'emb.weight':ec},'class_names':labs}
    def forward(m,b): return m(pack(b))
    def describe(i): return rows[i][0][0]
    def extra_metrics(y,lg):
        p=lg.argmax(1)
        if len(y)==ng+len(ENV): return {'pl_f1':f1(y[:ng],p[:ng]),'pl_acc':100*float((y[:ng]==p[:ng]).mean()),'en_f1':f1(y[ng:],p[ng:])}
        return {'pl_f1':f1(y,p),'pl_acc':100*float((y==p).mean()),'en_f1':-1.}
    def guard(part,b,a):
        if a['pl_f1']<b['pl_f1']: return False,'Polish F1 falls'
        if part=='guard' and a['en_f1']<b['en_f1']-1.0: return False,'English F1 falls by more than 1 point (%.2f -> %.2f)'%(b['en_f1'],a['en_f1'])
        return True
    return dict(load_model=load_model,load_data=load_data,forward=forward,describe=describe,extra_metrics=extra_metrics,guard=guard)
