"""Part A of study 14: model, forward function, texts, labels, split and published repairs of each language-model case.
Name: kind_model_seed, for example l1_en_0. Kinds: h healthy, l1 rounding to 5 bits, l2 unbalanced, l3 classes later, l4 two experts merged."""
import sys;from lmtrain import *;import lmbig
BITS=5;BITSOF={'en':5,'es':5,'smol':int(__import__('os').environ.get('SMOL',5)),'qwen':int(__import__('os').environ.get('QWEN',7))}        # rule: 5 bits; Qwen breaks earlier (7 bits)
def q_(w,s): return torch.round(w/s)*s
class RLin(nn.Linear):          # one scale for each matrix, taken from the largest weight; the weight itself is stored as a float
    def forward(s,x): return F.linear(x,q_(s.weight,s.weight.abs().max()/(2**(BITS-1)-1)),s.bias)
class REmb(nn.Embedding):
    def forward(s,x): return q_(F.embedding(x,s.weight),s.weight.abs().max()/(2**(BITS-1)-1))
def rounding(m,skip=()):
    for n,x in m.named_modules():
        if type(x) is nn.Linear and n not in skip: x.__class__=RLin
        if type(x) is nn.Embedding: x.__class__=REmb
    return m
def batches(X,bs=50): q=sorted(range(len(X)),key=lambda i:len(X[i]));return [q[a:a+bs] for a in range(0,len(q),bs)]
def obj(L): o=np.empty(len(L),object);o[:]=L;return o
def net(kind,lg,sd,bits=True):
    global BITS;BITS=BITSOF[lg]
    if lg in lmbig.NM:
        f=Z+f'big_{lg}.pt'
        m=lmbig.load(lg,193);h=torch.load(f,weights_only=True)[f'head_{sd}'];m.out.weight.data.copy_(h[0]);m.out.bias.data.copy_(h[1]);fw=lambda m,x:m(list(x))
    else:
        m=base(lg);S=torch.load(Z+f'{kind}_{lg}_{sd}.pt',weights_only=True);m.old=S.pop('old').numpy();m.count=S.pop('count').numpy();r=m.load_state_dict(S,strict=False);assert not r.unexpected_keys;fw=lambda m,x:m(pack(list(x),m.pad))
    m.requires_grad_(False).eval()
    return (rounding(m) if kind=='l1' and bits else m),fw
def data(lg):
    if lg in lmbig.NM: _,te,labs=texts('en');k=lmbig.tok(lg);return obj([k(u) for u,_ in te]),np.array([y for _,y in te]),labs,[u for u,_ in te]
    _,_,X,Y,labs,U=T(lg);return obj(X),Y,labs,U
def case(c):
    kind,lg,sd=c.split('_');m,fw=net(kind,lg,int(sd));X,Y,labs,U=data(lg);n=min(len(X),1600 if lg in lmbig.NM else 2600);return m,fw,X[:n],Y[:n],(300,300,n-600)
if __name__=='__main__':
    for lg in('en','es'): X,Y,labs,U=data(lg);print(lg,len(X),len(labs),'classes in 2600:',len(set(Y[:2600])),U[0])
