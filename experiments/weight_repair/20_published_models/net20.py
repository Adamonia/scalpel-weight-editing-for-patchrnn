"""Neutral model code for the agents (model.py) and the conversion of the published weights into it."""
MODEL = '''import torch,torch.nn as nn,numpy as np,os,pickle
F=nn.functional;torch.set_num_threads(1);HERE=os.path.dirname(os.path.abspath(__file__))+"/"
PAD={pad};EPS={eps}
class Layer(nn.Module):
    def __init__(s,d=768,h=3072): super().__init__();s.q,s.k,s.v,s.o=[nn.Linear(d,d) for _ in range(4)];s.norm1=nn.LayerNorm(d,eps=EPS);s.up=nn.Linear(d,h);s.down=nn.Linear(h,d);s.norm2=nn.LayerNorm(d,eps=EPS)
    def forward(s,x,mask):
        B,T,D=x.shape;f=lambda l:l(x).view(B,T,12,64).transpose(1,2);a=F.scaled_dot_product_attention(f(s.q),f(s.k),f(s.v),attn_mask=mask).transpose(1,2).reshape(B,T,D)
        x=s.norm1(x+s.o(a));return s.norm2(x+s.down(F.gelu(s.up(x))))
class Net(nn.Module):               # pre-trained encoder; the state of the first token goes to the output layers
    def __init__(s): super().__init__();s.word=nn.Embedding({vocab},768);s.pos=nn.Embedding({npos},768);s.norm=nn.LayerNorm(768,eps=EPS);s.layers=nn.ModuleList([Layer() for _ in range({n})]);s.pre=nn.Linear(768,768);s.out=nn.Linear(768,{outs})
    def forward(s,x): h=s.norm(s.word(x)+s.pos.weight[:x.shape[1]]);m=x!=PAD;[h:=l(h,m[:,None,None]) for l in s.layers];return s.out({act}(s.pre(h[:,0])))
def classes(l):                     # {note}
    return {merge}
def load():
    m=Net();m.load_state_dict(torch.load(HERE+"weights.pt",weights_only=True,mmap=True));return m.eval().requires_grad_(False)
@torch.no_grad()
def forward(m,X,bs=25):             # X: list of token-id tuples; returns the logits of the classes in the same order
    q=sorted(range(len(X)),key=lambda i:len(X[i]));O=None
    for a in range(0,len(q),bs):
        j=q[a:a+bs];L=max(len(X[i]) for i in j);l=classes(m(torch.tensor([list(X[i])+[PAD]*(L-len(X[i])) for i in j])))
        if O is None: O=torch.zeros(len(X),l.shape[1])
        O[j]=l
    return O
def diag():
    d=pickle.load(open(HERE+"diag.pkl","rb"));return d["x"],d["y"],d["class_names"],d.get("text")
'''
NAMES = dict(m1='SamLowe/roberta-base-go_emotions', m2='distilbert/distilbert-base-uncased-finetuned-sst-2-english', m3='martin-ha/toxic-comment-model', m4='unitary/toxic-bert',
             m5='typeform/distilbert-base-uncased-mnli', m6='cross-encoder/nli-distilroberta-base', m7='assemblyai/distilbert-base-uncased-qqp', m8='fmops/distilbert-prompt-injection',
             h1='fabriceyhc/bert-base-uncased-ag_news', h2='lvwerra/distilbert-imdb')
CASE = dict(m1='e1', m2='s2', m3='t1', m4='t2', m5='n1', m6='n2', m7='q1', m8='i1', h1='h1', h2='h2')

def convert(sd):
    """Published state dict (DistilBERT, BERT or RoBERTa with a classification head) -> state dict of Net."""
    import torch
    sd = {k.replace('LayerNorm.gamma', 'LayerNorm.weight').replace('LayerNorm.beta', 'LayerNorm.bias'): v.float() for k, v in sd.items()}; o = {}
    def put(new, old):
        for p in ('weight', 'bias'): o[new + '.' + p] = sd[old + '.' + p].clone()
    if 'pre_classifier.weight' in sd:
        b = 'distilbert.'; o['word.weight'] = sd[b + 'embeddings.word_embeddings.weight']; o['pos.weight'] = sd[b + 'embeddings.position_embeddings.weight']; put('norm', b + 'embeddings.LayerNorm')
        n = 1 + max(int(k.split('.')[3]) for k in sd if k.startswith(b + 'transformer.layer.'))
        for i in range(n):
            a = b + 'transformer.layer.%d.' % i
            for x, y in dict(q='attention.q_lin', k='attention.k_lin', v='attention.v_lin', o='attention.out_lin', norm1='sa_layer_norm', up='ffn.lin1', down='ffn.lin2', norm2='output_layer_norm').items(): put('layers.%d.%s' % (i, x), a + y)
        put('pre', 'pre_classifier'); put('out', 'classifier')
    else:
        r = any(k.startswith('roberta.') for k in sd); b = 'roberta.' if r else 'bert.'; e = b + 'embeddings.'; pos = sd[e + 'position_embeddings.weight'] + sd[e + 'token_type_embeddings.weight'][0]
        o['word.weight'] = sd[e + 'word_embeddings.weight']; o['pos.weight'] = pos[2:].clone() if r else pos; put('norm', e + 'LayerNorm')
        n = 1 + max(int(k.split('.')[3]) for k in sd if k.startswith(b + 'encoder.layer.'))
        for i in range(n):
            a = b + 'encoder.layer.%d.' % i
            for x, y in dict(q='attention.self.query', k='attention.self.key', v='attention.self.value', o='attention.output.dense', norm1='attention.output.LayerNorm', up='intermediate.dense', down='output.dense', norm2='output.LayerNorm').items(): put('layers.%d.%s' % (i, x), a + y)
        put('pre', 'classifier.dense' if r else b + 'pooler.dense'); put('out', 'classifier.out_proj' if r else 'classifier')
    return {k: v.clone() for k, v in o.items()}, n, ('d' if 'pre_classifier.weight' in sd else 'r' if any(k.startswith('roberta.') for k in sd) else 'b')

def source(k, o, n, kind):
    outs = o['out.weight'].shape[0]; note, merge = 'one output for each class', 'l'
    if k in ('m5', 'm6'):
        e = 0 if k == 'm5' else 1; rest = [i for i in range(3) if i != e]; note = 'three outputs; output %d means yes, the two others mean no' % e; merge = 'torch.stack([l[:,%s].logsumexp(1),l[:,%d]],1)' % (rest, e)
    if k == 'm4': note = 'six separate yes/no outputs; output 0 means toxic, the others are not used here'; merge = 'torch.stack([torch.zeros_like(l[:,0]),l[:,0]],1)'
    s = MODEL
    for a, b in dict(pad=1 if kind == 'r' else 0, eps='1e-5' if kind == 'r' else '1e-12', vocab=o['word.weight'].shape[0], npos=o['pos.weight'].shape[0], n=n, outs=outs, act='F.relu' if kind == 'd' else 'torch.tanh', note=note, merge=merge).items(): s = s.replace('{%s}' % a, str(b))
    return s
