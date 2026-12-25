# closed-form repair: cross-layer range equalization (respects ReLU6), then bias correction from activation means
import sys
from common import *
Q=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
m=M.load();x,y,cn,_=M.diag();x=np.asarray(x);y=np.asarray(y)
q0,f0=torch.load('logits0.pt');names=[n for n,_ in layers(m)];L=dict(layers(m));allf=set(names)
setfloat(m,allf)
# per-channel preactivation maxima (quantile Q over image maxima) for layers followed by ReLU6
mx={}
def hk(n):
    def h(mod,i,o): mx.setdefault(n,[]).append(o.flatten(2).max(2).values if o.dim()==4 else o)
    return h
H=[L[n].register_forward_hook(hk(n)) for n in names];run(m,x);[h.remove() for h in H]
mx={n:torch.cat(v).quantile(Q,0) for n,v in mx.items()}
pairs=[('conv_stem','blocks.0.0.conv_dw'),('blocks.0.0.conv_dw','blocks.0.0.conv_pw')]
blk=sorted({n.rsplit('.',1)[0] for n in names if n.startswith('blocks.') and n[7]!='0'})
for b in blk: pairs+=[(b+'.conv_pw',b+'.conv_dw'),(b+'.conv_dw',b+'.conv_pwl')]
pairs+=[('conv_head','classifier')]
groups=[(['blocks.0.0.conv_pw'],['blocks.1.0.conv_pw'])]
st={}
for b in blk: st.setdefault(b[7],[]).append(b)
for s in '123456':
    nx=[st[str(int(s)+1)][0]+'.conv_pw'] if s!='6' else ['conv_head']
    groups.append(([b+'.conv_pwl' for b in st[s]],[b+'.conv_pw' for b in st[s][1:]]+nx))
def rr(w): return w.abs().flatten(1).max(1).values
def rc(l): return rr(l.weight) if getattr(l,'groups',1)>1 else rr(l.weight.transpose(0,1))
def sr(l,a): l.weight.mul_(a.view(-1,*[1]*(l.weight.dim()-1))); l.bias.mul_(a)
def sc(l,a):
    if getattr(l,'groups',1)>1: l.weight.div_(a.view(-1,1,1,1))
    else: l.weight.div_(a.view(1,-1,*[1]*(l.weight.dim()-2)))
cum={p[0]:torch.ones(len(L[p[0]].bias)) for p in pairs}
with torch.no_grad():
    for it in range(40):
        for A,B in pairs:
            a=L[A];b=L[B];r1=rr(a.weight).clamp(min=1e-9);r2=rc(b).clamp(min=1e-9)
            r1n=r1/rr(a.weight).max();r2n=r2/r2.max()
            s=(r2n/r1n).sqrt()*1.0
            c=cum[A];M0=mx[A];hi=torch.where(M0<6,5.7/M0.clamp(min=1e-3),torch.ones_like(M0)).clamp(max=100).clamp(min=1.0)
            lo=torch.where(M0<6,torch.full_like(M0,1e-2),torch.ones_like(M0))
            new=torch.minimum(torch.maximum(c*s,lo),hi);s=new/c;cum[A]=new
            sr(a,s);sc(b,s)
        for As,Bs in groups:
            r1=torch.stack([rr(L[n].weight)/rr(L[n].weight).max() for n in As]).max(0).values
            r2=torch.stack([rc(L[n])/rc(L[n]).max() for n in Bs]).max(0).values
            s=(r2.clamp(min=1e-6)/r1.clamp(min=1e-6)).sqrt()
            for n in As: sr(L[n],s)
            for n in Bs: sc(L[n],s)
f1=run(m,x);print('float after CLE',met(f1,y),'max logit diff',(f1-f0).abs().max().item(),flush=True)
setfloat(m,set());q1=run(m,x);print('quant after CLE',met(q1,y),'agree',(q1.argmax(1)==f0.argmax(1)).float().mean().item(),flush=True)
torch.save({k:v.clone() for k,v in m.state_dict().items()},'cle.pt')
for n in names:
    w=L[n].weight.detach();e=M.stored(w)-w;sq=(w.flatten(1)**2).sum(1)/(e.flatten(1)**2).sum(1).clamp(min=1e-20);print(n.replace('blocks.',''),round(10*torch.log10(sq.median()).item(),1),end='; ')
print()
def means():
    d={}
    def hk(n):
        def h(mod,i,o): d[n]=d.get(n,0)+(o.mean((2,3)) if o.dim()==4 else o).sum(0)
        return h
    H=[L[n].register_forward_hook(hk(n)) for n in names];o=run(m,x);[h.remove() for h in H];return {n:v/len(x) for n,v in d.items()},o
setfloat(m,allf);T,_=means();setfloat(m,set())
# sequential correction inside one pass: fix each layer after its predecessors are fixed
def seq():
    bs=25;d=[]
    # layerwise: use forward hooks that correct with the full batch at once in chunks -> repeat damped passes instead
for it in range(12):
    C,o=means();print(it,met(o,y),'agree',(o.argmax(1)==f0.argmax(1)).float().mean().item(),flush=True)
    with torch.no_grad():
        for n in names: L[n].bias.add_(0.5*(T[n]-C[n]))
o=run(m,x);print('final',met(o,y),'agree',(o.argmax(1)==f0.argmax(1)).float().mean().item())
torch.save(m.state_dict(),'fix.pt')
