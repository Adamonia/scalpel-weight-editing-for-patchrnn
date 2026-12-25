"""Decoder language models (SmolLM2-360M, Qwen2.5-0.5B) with one output layer for the voice commands. Pilot: which rounding damages them?"""
import sys,json,time,resource;from lmdata import *;import transformers as T_;from safetensors.torch import load_file;from tokenizers import Tokenizer
H='/home/claude/lm_dl/hf/';NM={'smol':'SmolLM2-360M','qwen':'Qwen2.5-0.5B'};torch.set_num_threads(int(__import__("os").environ.get("NT",2)))
class Big(nn.Module):
    def __init__(s,name,K): super().__init__();c=T_.AutoConfig.from_pretrained(H+NM[name]);c.torch_dtype=torch.float32;s.lm=T_.AutoModel.from_config(c).float();s.out=nn.Linear(c.hidden_size,K);s.pad=0
    def feat(s,x,m): h=s.lm(input_ids=x,attention_mask=m.long(),use_cache=False).last_hidden_state;w=m[...,None];return (h*w).sum(1)/w.sum(1)
    def forward(s,X): L=max(len(a) for a in X);x=torch.tensor([list(a)+[0]*(L-len(a)) for a in X]);m=torch.tensor([[1]*len(a)+[0]*(L-len(a)) for a in X]).bool();return s.out(s.feat(x,m))
def load(name,K):
    m=Big(name,K);S={k.removeprefix('model.'):v.float() for k,v in load_file(H+NM[name]+'/model.safetensors').items() if not k.startswith('lm_head')};r=m.lm.load_state_dict(S,strict=False);assert not [k for k in r.missing_keys if 'inv_freq' not in k] and not r.unexpected_keys,r;return m.eval()
def tok(name): k=Tokenizer.from_file(H+NM[name]+'/tokenizer.json');return lambda u:tuple(k.encode(u).ids[:62])
@torch.no_grad()
def feats(m,X,bs=50):
    q=sorted(range(len(X)),key=lambda i:len(X[i]));O=torch.zeros(len(X),m.out.in_features);o=m.out;m.out=nn.Identity()
    for a in range(0,len(q),bs): j=q[a:a+bs];O[j]=m([X[i] for i in j])
    m.out=o;return O
def head(m,F_,y,sd):
    torch.manual_seed(sd);mu,s=F_.mean(0),F_.std(0)+1e-6;h=nn.Linear(F_.shape[1],m.out.out_features);o=torch.optim.AdamW(h.parameters(),1e-2,weight_decay=1e-2);y=torch.as_tensor(y)
    for _ in range(200): l=F.cross_entropy(h((F_-mu)/s),y);o.zero_grad();l.backward();o.step()
    with torch.no_grad(): m.out.weight.copy_(h.weight/s);m.out.bias.copy_(h.bias-(h.weight*(mu/s)).sum(1))
def round_(m,bits):
    with torch.no_grad():
        for n,p in m.named_parameters():
            if p.dim()==2: s=p.abs().max()/(2**(bits-1)-1);p.copy_((p/s).round()*s)
if __name__=='__main__':
    for name in sys.argv[1:]:
        tr,te,labs=texts('en');s={u for u,_ in te};tr=[x for x in tr if x[0] not in s];p=np.random.default_rng(100).permutation(len(tr))[:3000];k=tok(name);X=[k(tr[i][0]) for i in p];y=[tr[i][1] for i in p];D=[k(u) for u,_ in te[:600]];Y=np.array([a for _,a in te[:600]])
        m=load(name,len(labs));t=time.time();FF=feats(m,X);print(name,'%.0fM'%(sum(q.numel() for q in m.parameters())/1e6),'3000 texts %.0fs'%(time.time()-t),flush=True);head(m,FF,y,0);A=lambda:100*np.mean(m.out(feats(m,D)).argmax(1).numpy()==Y);print(' not rounded %.1f'%A(),flush=True);S={n:q.detach().half().clone() for n,q in m.named_parameters()}
        for b in(8,7,6,5):
            with torch.no_grad(): [q.copy_(S[n]) for n,q in m.named_parameters()]
            round_(m,b);print(f' {b} bits, one scale per matrix: %.1f'%A(),'peak %.1f GB'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),flush=True)
