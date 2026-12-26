"""Study 18, part B: GPTQ (Frantar et al.) and AdaRound (Nagel et al.) for the five rounded language models, on one GPU.
Same number format as in the study: symmetric, one scale for each matrix, scale = largest weight / (2^(bits-1)-1). Calibration: the 300 diagnostic texts, no labels.
Range of the scale: "max" = largest weight, "mse" = clipped to the range with the smallest squared rounding error. The table of positions in the two encoders is not rounded, as in the study. Output: logits of all texts. The final labels are not on this computer."""
import sys,json,time,hashlib;from pathlib import Path;import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
HERE=Path(__file__).resolve().parent;ENC=HERE.parent/'gpu_enc';DEC=HERE.parent/'gpu_ft';DEV='cuda' if torch.cuda.is_available() else 'cpu';ITERS=2000
class Layer(nn.Module):
    def __init__(s,d=768,h=3072): super().__init__();s.q,s.k,s.v,s.o=[nn.Linear(d,d) for _ in range(4)];s.norm1=nn.LayerNorm(d);s.up=nn.Linear(d,h);s.down=nn.Linear(h,d);s.norm2=nn.LayerNorm(d)
    def forward(s,x,mask):
        B,T,D=x.shape;f=lambda l:l(x).view(B,T,12,64).transpose(1,2);a=F.scaled_dot_product_attention(f(s.q),f(s.k),f(s.v),attn_mask=mask).transpose(1,2).reshape(B,T,D);x=s.norm1(x+s.o(a));return s.norm2(x+s.down(F.gelu(s.up(x))))
class Enc(nn.Module):
    def __init__(s,vocab,classes,pad,L): super().__init__();s.pad=pad;s.word=nn.Embedding(vocab,768);s.pos=nn.Embedding(66,768);s.norm=nn.LayerNorm(768);s.layers=nn.ModuleList([Layer() for _ in range(L)]);s.out=nn.Linear(768,classes)
    def forward(s,X):
        T=max(map(len,X));x=torch.tensor([list(a)+[s.pad]*(T-len(a)) for a in X],device=DEV);m=x!=s.pad;s.mask=m;h=s.norm(s.word(x)+s.pos.weight[:T])
        for l in s.layers: h=l(h,m[:,None,None])
        w=m[...,None];return s.out((h*w).sum(1)/w.sum(1))
class Dec(nn.Module):
    def __init__(s,hub,head):
        super().__init__();import transformers;s.lm=transformers.AutoModel.from_pretrained(hub).float();w,b=torch.load(head,weights_only=True)['head_0'];s.out=nn.Linear(w.shape[1],w.shape[0]);s.out.weight.data.copy_(w);s.out.bias.data.copy_(b)
    def forward(s,X):
        n=max(map(len,X));x=torch.tensor([list(a)+[0]*(n-len(a)) for a in X],device=DEV);k=torch.tensor([[1]*len(a)+[0]*(n-len(a)) for a in X],device=DEV);s.mask=k.bool();h=s.lm(input_ids=x,attention_mask=k,use_cache=False).last_hidden_state;k=k[...,None].bool();return s.out((h*k).sum(1)/k.sum(1))
def build(c):
    if c in('smol','qwen'):
        d=json.loads((DEC/f'data_{c}.json').read_text());return lambda:Dec({'smol':'HuggingFaceTB/SmolLM2-360M','qwen':'Qwen/Qwen2.5-0.5B'}[c],DEC/f'big_{c}.pt'),d['tokens'],d['labels_first_600'],{'smol':5,'qwen':7}[c]
    lang=c.split('_')[1];I=json.loads((ENC/f'info_{lang}.json').read_text());b=b''.join((ENC/f'weights_{lang}.{i:02d}').read_bytes() for i in range(I['parts']));assert hashlib.sha256(b).hexdigest()==I['sha256']
    W={k:torch.from_numpy(np.frombuffer(b,np.float32,int(np.prod(s)),o).reshape(s).copy()) for k,(o,s) in I['index'].items()};S={k[5:]:v for k,v in W.items() if k.startswith('base.')};S.update({k[len(c)+1:]:v for k,v in W.items() if k.startswith(c+'.')})
    def f(): m=Enc(I['vocab'],I['classes'],I['pad'],I['layers']);m.load_state_dict(S);return m
    return f,I['tokens'],I['labels_first_600'],5
class Stop(Exception): pass
def batches(X,bs=50): q=sorted(range(len(X)),key=lambda i:len(X[i]));return [q[a:a+bs] for a in range(0,len(q),bs)]
@torch.no_grad()
def logits(m,X):
    O=None
    for j in batches(X,100):
        l=m([X[i] for i in j])
        if O is None: O=torch.zeros(len(X),l.shape[1],device=DEV)
        O[j]=l
    return O.float().cpu().numpy()
@torch.no_grad()
def inputs(m,layer,X,out=False):          # inputs (or outputs) of one layer for all real tokens
    R=[]
    def h(q,i,o):
        x=(o if out else i[0]).float();R.append(x[m.mask] if x.dim()==3 else x);raise Stop
    k=layer.register_forward_hook(h)
    for j in batches(X):
        try: m([X[i] for i in j])
        except Stop: pass
    k.remove();return torch.cat(R)
@torch.no_grad()
def scale(w,bits,rng):
    M=w.abs().max();N=2**(bits-1)-1
    if rng=='max': return M/N,N
    e=[]
    for f in np.linspace(.1,1,19): s=M*float(f)/N;e.append(float((w-torch.clamp(torch.round(w/s),-N,N)*s).square().sum()))
    return M*float(np.linspace(.1,1,19)[int(np.argmin(e))])/N,N
def pin(q,w,N):                           # the largest level must be used, because the format takes the scale from the largest stored weight
    if q.abs().max()<N: i=w.abs().argmax();q.view(-1)[i]=N*torch.sign(w.view(-1)[i])
    return q
@torch.no_grad()
def gptq(w,x,s,N,damp=.01,B=128):
    x=x.double();H=2*x.T@x/len(x);W=w.double().clone();d=torch.diag(H)==0;H[d,d]=1;W[:,d]=0;n=len(H);H+=torch.eye(n,device=H.device,dtype=H.dtype)*damp*torch.diag(H).mean();U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)),upper=True);Q=torch.zeros_like(W);s=float(s)
    for a in range(0,n,B):
        b=min(a+B,n);w1=W[:,a:b].clone();u=U[a:b,a:b];E=torch.zeros_like(w1)
        for i in range(b-a): q=torch.clamp(torch.round(w1[:,i]/s),-N,N);Q[:,a+i]=q;e=(w1[:,i]-q*s)/u[i,i];w1[:,i:]-=e[:,None]@u[i,i:][None];E[:,i]=e
        W[:,b:]-=E@U[a:b,b:]
    return Q.float()
def adaround(w,b,x,t,s,N,seed=0):         # x: inputs with the earlier layers rounded; t: outputs of the layer in the model without rounding
    torch.manual_seed(seed);s=float(s);fl=torch.floor(w/s);r=(w/s-fl).clamp(1e-3,1-1e-3);V=(-torch.log(1.2/(r+.1)-1)).detach().requires_grad_(True);o=torch.optim.Adam([V],lr=1e-2);h=lambda:(torch.sigmoid(V)*1.2-.1).clamp(0,1)
    with torch.no_grad(): e0=((F.linear(x,torch.clamp(torch.round(w/s),-N,N)*s,b)-t)**2).mean().clamp(min=1e-20)
    for k in range(ITERS):
        j=torch.randint(len(x),(min(256,len(x)),),device=x.device);g=h();l=((F.linear(x[j],torch.clamp(fl+g,-N,N)*s,b)-t[j])**2).mean()/e0
        if k>.2*ITERS: beta=2+18*(1-(k/ITERS-.2)/.8);l=l+(1-(2*g-1).abs().clamp(min=1e-6)**beta).mean()
        o.zero_grad();l.backward();o.step()
    with torch.no_grad(): return torch.clamp(fl+(h()>=.5).float(),-N,N)
def run(c):
    f,X,y,bits=build(c);y=np.array(y);D=X[:300];acc=lambda L,a,b:100*float(np.mean(L[a:b].argmax(1)==y[a:b]));m0=f().to(DEV).eval().requires_grad_(False);R={'not_rounded':logits(m0,X)};I={}
    ORD=[];hs=[q.register_forward_hook(lambda q,i,o,n=n:ORD.append(n)) for n,q in m0.named_modules() if type(q) is nn.Linear];logits(m0,D[:2]);[k.remove() for k in hs]
    print(c,bits,'bits',len(ORD),'matrices | not rounded: diag %.1f guard %.1f'%(acc(R['not_rounded'],0,300),acc(R['not_rounded'],300,600)),flush=True)
    for rng in('max','mse'):
        for how in('nearest','gptq','adaround'):
            t0=time.time();m=f().to(DEV).eval().requires_grad_(False);P=dict(m.named_modules())
            for n,q in m.named_modules():
                if type(q) is nn.Embedding and n!='pos': s,N=scale(q.weight,bits,rng);q.weight.copy_(pin(torch.clamp(torch.round(q.weight/s),-N,N),q.weight,N)*s)
            for n in ORD:
                q=P[n];w=q.weight.clone();s,N=scale(w,bits,rng)
                if how=='nearest': Q=torch.clamp(torch.round(w/s),-N,N)
                else:
                    x=inputs(m,q,D);Q=gptq(w,x,s,N) if how=='gptq' else adaround(w,q.bias,x,inputs(m0,dict(m0.named_modules())[n],D,True),s,N)
                q.weight.copy_(pin(Q,w,N)*s)
            for n,q in m.named_modules():          # check of the format: rounding with the scale from the largest stored weight changes nothing
                if type(q) in(nn.Linear,nn.Embedding) and n!='pos': s=q.weight.abs().max()/(2**(bits-1)-1);assert float((torch.round(q.weight/s)*s-q.weight).abs().max())<1e-4*float(q.weight.abs().max()),n
            L=logits(m,X);R[f'{how}_{rng}']=L;I[f'{how}_{rng}']=dict(diag=acc(L,0,300),guard=acc(L,300,600),seconds=round(time.time()-t0,1));print('  ',how,rng,I[f'{how}_{rng}'],flush=True);del m,P
            if DEV=='cuda': torch.cuda.empty_cache()
    np.savez_compressed(HERE/f'q_{c}.npz',**{k:v.astype(np.float32) for k,v in R.items()});(HERE/f'q_{c}.json').write_text(json.dumps(dict(model=c,bits=bits,iterations=ITERS,options=I,gpu=torch.cuda.get_device_name(0) if DEV=='cuda' else None,peak_GPU_GB=round(torch.cuda.max_memory_allocated()/1e9,2) if DEV=='cuda' else None)))
if __name__=='__main__':
    for c in sys.argv[1:] or ['l1_en_0','l1_en_1','l1_es_0','smol','qwen']: run(c)
    print('ALL DONE',flush=True)
