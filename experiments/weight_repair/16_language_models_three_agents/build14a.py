"""Folders for part A (language models). One folder at a time: python build14a.py w01 w02 ..."""
import sys,os,shutil,pickle,importlib.util;from blind14 import RUN;from lmcase import *;import lmcase as LC
D='/home/claude/runs14/';HEAD='import torch,torch.nn as nn,numpy as np,os,pickle\nF=nn.functional;torch.set_num_threads(1);HERE=os.path.dirname(os.path.abspath(__file__))+"/"\n'
RND='''BITS=5
def q_(w,s): return torch.round(w/s)*s
class RLin(nn.Linear):          # stored as 5-bit integers, one scale for each matrix (from its largest weight)
    def forward(s,x): return F.linear(x,q_(s.weight,s.weight.abs().max()/(2**(BITS-1)-1)),s.bias)
class REmb(nn.Embedding):
    def forward(s,x): return q_(F.embedding(x,s.weight),s.weight.abs().max()/(2**(BITS-1)-1))
def rounding(m):
    for x in m.modules():
        if type(x) is nn.Linear: x.__class__=RLin
        if type(x) is nn.Embedding: x.__class__=REmb
    return m
'''
TAIL='''
def load():
    m=make();m.load_state_dict({k:v.float() for k,v in torch.load(HERE+"weights.pt",weights_only=True,mmap=True).items()});return m.eval().requires_grad_(False)
@torch.no_grad()
def forward(m,X,bs=50):         # X: list of token-id tuples; returns logits in the same order
    q=sorted(range(len(X)),key=lambda i:len(X[i]));O=None
    for a in range(0,len(q),bs):
        j=q[a:a+bs];l=run(m,[X[i] for i in j])
        if O is None: O=torch.zeros(len(X),l.shape[1])
        O[j]=l
    return O
def diag():
    d=pickle.load(open(HERE+"diag.pkl","rb"));return d["x"],d["y"],d["class_names"],d.get("text")
'''
t0=open('/home/claude/runs14/u01/TASK.md').read().replace('runs14/u01','runs14/ID')
def build(r):
    c=RUN[r][1];kind,lg,sd=c.split('_');m,fw,X,y,sp=case(c);_,_,labs,U=data(lg);d=D+r;shutil.rmtree(d,ignore_errors=True);os.makedirs(d);rd=RND.replace('BITS=5',f'BITS={LC.BITS}').replace('5-bit',f'{LC.BITS}-bit') if kind=='l1' else '';w='rounding(' if rd else '('
    if lg in lmbig.NM:
        shutil.copy(lmbig.H+lmbig.NM[lg]+'/config.json',d+'/config.json')
        src=HEAD+'import transformers\n'+rd+f'''class Net(nn.Module):               # pre-trained language model, mean of the last states, one output layer
    def __init__(s,classes): super().__init__();c=transformers.AutoConfig.from_pretrained(HERE+"config.json");c.torch_dtype=torch.float32;s.lm=transformers.AutoModel.from_config(c).float();s.out=nn.Linear(c.hidden_size,classes)
    def forward(s,x,m): h=s.lm(input_ids=x,attention_mask=m.long(),use_cache=False).last_hidden_state;w=m[...,None];return s.out((h*w).sum(1)/w.sum(1))
def make(): return {w}Net({len(labs)}))
def run(m,X): L=max(len(a) for a in X);return m(torch.tensor([list(a)+[0]*(L-len(a)) for a in X]),torch.tensor([[1]*len(a)+[0]*(L-len(a)) for a in X]).bool())
'''
        card=f'Classifier of English voice commands, {len(labs)} intents. Pre-trained language model with {sum(p.numel() for p in m.parameters())/1e6:.0f} million parameters and one output layer.'
    else:
        n=open('lmnet.py').read();n=n[n.index('class Layer'):];a=n[:n.index('    def lower')]+'''    def forward(s,x): h=s.norm(s.word(x)+s.pos.weight[:x.shape[1]]);m=x!=PAD;[h:=l(h,m[:,None,None]) for l in s.layers];w=m[...,None];return s.out((h*w).sum(1)/w.sum(1))
'''
        src=HEAD+rd+f'PAD={m.pad}\n'+a+f'def make(): return {w}Net({m.word.weight.shape[0]},{len(labs)}))\ndef run(m,X): L=max(len(a) for a in X);return m(torch.tensor([list(a)+[PAD]*(L-len(a)) for a in X]))\n'
        card=f'Classifier of {dict(en="English",es="Spanish")[lg]} voice commands, {len(labs)} intents. Pre-trained encoder with {sum(p.numel() for p in m.parameters())/1e6:.0f} million parameters, fine-tuned.'
    torch.save({k:(v.bfloat16() if lg in lmbig.NM and k!='out.weight' and k!='out.bias' else v).clone() for k,v in m.state_dict().items()},d+'/weights.pt');open(d+'/model.py','w').write(src+TAIL);open(d+'/README.txt','w').write(card+'\n');shutil.copy('/home/claude/runs14/u01/tool',d)
    pickle.dump({'x':[tuple(int(i) for i in x) for x in X[:300]],'y':np.asarray(y[:300]),'class_names':list(labs),'text':list(U[:300])},open(d+'/diag.pkl','wb'))
    t=t0.replace('ID',r) if False else t0.replace('runs14/ID','runs14/'+r);t=t.replace('5. The machine is shared: use one CPU thread and keep scripts short.','5. The machine is shared and has 8 GB of memory: use one CPU thread, load the model once per script, and keep scripts short. One pass over 300 samples takes about 10 to 60 seconds.');assert 'about 10 to 60' in t;open(d+'/TASK.md','w').write(t)
    with torch.no_grad(): a=torch.cat([fw(m,X[i:i+20]) for i in range(0,60,20)]).argmax(1).numpy()
    del m;s=importlib.util.spec_from_file_location('mod_'+r,d+'/model.py');S=importlib.util.module_from_spec(s);s.loader.exec_module(S);b=S.forward(S.load(),S.diag()[0][:60]).argmax(1).numpy();print(r,c,'same answers %d/60'%(a==b).sum(),card,flush=True);shutil.rmtree(d+'/__pycache__',ignore_errors=True)
for r in sys.argv[1:]: build(r)
