from lib import *
import sys
QP=float(sys.argv[1])
try: S=torch.load('stats.pt')
except FileNotFoundError:
    S={};hs=[]
    def mk(n):
        def h(k,i,o):
            f=o.transpose(0,1).flatten(1).float();N=f.shape[1]
            ix=[N-1-int(N*p) for p in (0,1e-4,1e-3,1e-2)];t=torch.from_numpy(np.partition(f.numpy(),ix,axis=1)[:,ix].copy())
            S[n]=torch.maximum(S[n],t) if n in S else t
        return h
    for a,_ in relu: hs.append(P[a].register_forward_hook(mk(a)))
    lf=run(False,300,50)
    for h in hs: h.remove()
    torch.save(S,'stats.pt');torch.save(lf,'lf.pt')
lf=torch.load('lf.pt')
col={0.:0,1e-4:1,1e-3:2,1e-2:3}[QP]
W={n:k.weight.data for n,k in mods}
sc_out={n:torch.ones(W[n].shape[0]) for n in W}; sc_in={n:torch.ones(W[n].shape[1]) for n in W}
base={n:w.clone() for n,w in W.items()}
def cur(n):
    dw=n.endswith('conv_dw'); w=base[n]*sc_out[n].view(-1,*[1]*(w0:=base[n].dim()-1))
    return w/sc_in_dw[n].view(-1,1,1,1) if dw else w/sc_in[n].view(1,-1,*[1]*(base[n].dim()-2))
sc_in_dw={n:torch.ones(W[n].shape[0]) for n in W if n.endswith('conv_dw')}
def rout(n,w): return w.abs().flatten(1).amax(1)/w.abs().max()
def rin(n,w): return rout(n,w) if n.endswith('conv_dw') else w.abs().transpose(0,1).flatten(1).amax(1)/w.abs().max()
def setin(n,a):
    if n.endswith('conv_dw'): sc_in_dw[n]=a
    else: sc_in[n]=a
for it in range(40):
    for a,b in relu:
        hi=6/S[a][:,col].clamp(min=1e-2); hi=torch.where(S[a][:,col]>=6,torch.ones(()),hi)
        lo=torch.where(S[a][:,col]>=6,torch.ones(()),torch.tensor(1e-3))
        r1=rout(a,cur(a));r2=rin(b,cur(b));ok=(r1>1e-6)&(r2>1e-6)
        s=torch.where(ok,(r2.clamp(min=1e-9)/r1.clamp(min=1e-9)).sqrt(),torch.ones(()))
        s=torch.minimum(torch.maximum(sc_out[a]*s,lo),hi);s=torch.where(ok,s,torch.ones(()))
        sc_out[a]=s;setin(b,s)
    for g in prod:
        r1=torch.stack([rout(n,cur(n)) for n in prod[g]]).amax(0);r2=torch.stack([rin(n,cur(n)) for n in cons[g]]).amax(0)
        s=sc_out[prod[g][0]]*torch.where((r1>1e-6)&(r2>1e-6),(r2/r1.clamp(min=1e-9)).sqrt(),torch.ones(()))
        for n in prod[g]: sc_out[n]=s
        for n in cons[g]: sc_in[n]=s
E1={};ed=[]
f=lambda v:[float('%.7g'%u) for u in v]
for n,k in mods:
    w=cur(n);e0=((orig(base[n])-base[n])**2).flatten(1).sum(1)/(base[n]**2).flatten(1).sum(1).clamp(min=1e-20)
    e1=((orig(w)-w)**2).flatten(1).sum(1)/(w**2).flatten(1).sum(1).clamp(min=1e-20)
    live=base[n].flatten(1).abs().amax(1)>1e-5
    print('%-20s median row relerr %.4f -> %.4f  p90 %.3f -> %.3f'%(n,e0[live].median(),e1[live].median(),e0[live].quantile(.9),e1[live].quantile(.9)))
    v=sc_out[n]/sc_in_dw[n] if n.endswith('conv_dw') else sc_out[n]
    ed.append(dict(op='vector',name=n+'.weight',axis=0,mode='scale',values=f(v)))
    if not n.endswith('conv_dw'): ed.append(dict(op='vector',name=n+'.weight',axis=1,mode='scale',values=f(1/sc_in[n])))
    ed.append(dict(op='vector',name=n+'.bias',axis=0,mode='scale',values=f(sc_out[n])))
    k.weight.data=w;k.bias.data=k.bias.data*sc_out[n]
json.dump(ed,open('cle_%g.json'%QP,'w'))
torch.save(m.state_dict(),'cle_%g.pt'%QP)
l=run(False,300);print('CLE float acc',acc(l),'agree',(l.argmax(1)==lf.argmax(1)).float().mean().item(),'ref',acc(lf))
l=run(True,300);print('CLE quant acc',acc(l),'agree',(l.argmax(1)==lf.argmax(1)).float().mean().item())
