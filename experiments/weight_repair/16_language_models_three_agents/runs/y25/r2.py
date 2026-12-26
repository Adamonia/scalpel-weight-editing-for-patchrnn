# exact rescalings (same float function), sequential per-matrix clipping, closed-form mean correction of out.bias
import torch,numpy as np,model,torch.nn as nn,json,sys,time
F=nn.functional
exec(open("f.py").read().split('for k in')[0])
setr(lambda n:False)
EQ=float(sys.argv[1]); SEQ=int(sys.argv[2]); tag=sys.argv[3]; NC=float(sys.argv[4])
pass
mx=lambda w,d:w.abs().amax(d).clamp_min(1e-8)
def gm(v): return v/v.log().mean().exp()
with torch.no_grad():
    for l in m.lm.layers:
        a,p=l.self_attn,l.mlp
        # norm weight up, following columns down
        for ln,ws in [(l.input_layernorm,[a.q_proj,a.k_proj,a.v_proj]),(l.post_attention_layernorm,[p.gate_proj,p.up_proj])]:
            s=gm(torch.stack([mx(w.weight,0)/mx(w.weight,0).median() for w in ws]).amax(0))**EQ
            for w in ws: w.weight/=s
            ln.weight*=s
        # mlp neurons: up row <-> down column
        s=gm((mx(p.down_proj.weight,0)/mx(p.up_proj.weight,1)).sqrt())**EQ
        p.up_proj.weight*=s[:,None];p.down_proj.weight/=s
        # value dims <-> output columns
        om=mx(a.o_proj.weight,0).view(5,3,64).amax(1).flatten()
        s=gm((om/mx(a.v_proj.weight,1)).sqrt())**EQ
        a.v_proj.weight*=s[:,None];a.o_proj.weight/=s.view(5,1,64).expand(5,3,64).reshape(-1)
norms={n:mod for n,mod in m.lm.named_modules() if type(mod).__name__.endswith('RMSNorm')}
C=[x[i] for i in range(1,300,int(sys.argv[5]))];L=max(len(a) for a in C)
mask=torch.tensor([[1]*len(a)+[0]*(L-len(a)) for a in C]).bool()
ref={};H={}
def cap(n):
    def f(mod,inp,out): ref[n]=out[mask].half()
    return f
hs=[mod.register_forward_hook(cap(n)) for n,mod in mods.items()]
hs+=[mod.register_forward_hook(cap(n)) for n,mod in norms.items()]
hs.append(m.out.register_forward_hook(lambda mod,i,o:H.__setitem__("f",i[0].clone())))
with torch.no_grad(): Lf=model.run(m,C)
for h in hs: h.remove()
fr=[1,.85,.72,.61,.52,.44,.37,.31,.26,.22,.18,.15,.12,.1,.07]
def q(w,a): t=w.abs().max()*a; return model.q_(w.clamp(-t,t),t/15)
def hk(n):
    def f(mod,inp,out):
        w=mod.weight;best=None
        i=inp[0][mask]
        if not SEQ: return
        for a in fr:
            Q=q(w,a);o=F.linear(i,Q) if isinstance(mod,nn.Linear) else F.embedding(i,Q)
            e=(o-ref[n].float()).pow(2).sum().item()
            if best is None or e<best[0]: best=(e,a)
            elif e>best[0]*1.5: break
        t=w.abs().max()*best[1];w.clamp_(-t,t)
        Q=q(w,1)
        return F.linear(inp[0],Q) if isinstance(mod,nn.Linear) else F.embedding(inp[0],Q)
    return f
if not SEQ:
    best=json.load(open("clip.json"))
    with torch.no_grad():
        for n,mod in mods.items():
            w=mod.weight;bs=min(fr,key=lambda a:((q(w,a)-w)**2).sum().item()) if EQ else best[n][0]
            t=w.abs().max()*bs;w.clamp_(-t,t)
else:
    hs=[mod.register_forward_hook(hk(n)) for n,mod in mods.items()]
    def nk(n):
        def f(mod,inp,out):
            r=(ref[n].float().pow(2).mean(0)/out[mask].pow(2).mean(0).clamp_min(1e-12)).sqrt().clamp(.5,2)**NC
            mod.weight*=r
            return out*r
        return f
    hs+=[mod.register_forward_hook(nk(n)) for n,mod in norms.items()]
    t0=time.time()
    with torch.no_grad(): model.run(m,C)
    for h in hs: h.remove()
    print("calib",time.time()-t0)
setr(lambda n:True)
h2=m.out.register_forward_hook(lambda mod,i,o:H.__setitem__("q",i[0].clone()))
with torch.no_grad(): model.run(m,C)
h2.remove()
ev(tag,lambda n:True)
d=H["q"].mean(0)-H["f"].mean(0)
with torch.no_grad(): m.out.bias-=m.out.weight@d
ev(tag+" biascorr",lambda n:True)
torch.save({k:v for k,v in m.state_dict().items()},"new_%s.pt"%tag) if SEQ else None
print("done",tag)
