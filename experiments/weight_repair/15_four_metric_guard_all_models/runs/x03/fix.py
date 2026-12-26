# cross-layer equalisation (limited by ReLU6) + analytic bias correction
import torch,numpy as np,model as M,json,copy
torch.manual_seed(0)
m=M.load();x,y,c,t=M.diag();y=torch.as_tensor(np.asarray(y));S=M.stored;cal=np.arange(0,300,3)
def quant(on): M.stored=S if on else (lambda w,bits=6:w)
def run(net,idx=range(300)):
    idx=np.asarray(idx)
    with torch.no_grad(): return torch.cat([M.forward(net,x[idx[i:i+10]]) for i in range(0,len(idx),10)])
def rep(n,l): print(n,'acc %.3f loss %.3f'%((l.argmax(1)==y).float().mean(),torch.nn.functional.cross_entropy(l,y)),flush=True)
D=dict(m.named_modules());L=[n for n in D if hasattr(D[n],'weight') and D[n].weight is not None and D[n].weight.dim()>1]
# activation tops, float model
top={n:[] for n in L}
hs=[D[n].register_forward_hook(lambda mod,i,o,n=n:top[n].append(o.flatten(2).transpose(0,1).flatten(1).kthvalue(max(1,int(.9995*o.shape[0]*o[0,0].numel())),1)[0]) if o.dim()==4 else None) for n in L]
quant(0);F0=run(m,cal);[h.remove() for h in hs]
A={n:torch.stack(top[n]).amax(0) for n in L if top[n]}
# channel links: (writers, readers, limited by ReLU6)
G=[(['conv_stem'],['blocks.0.0.conv_dw'],1),(['blocks.0.0.conv_dw'],['blocks.0.0.conv_pw'],1),(['conv_head'],['classifier'],1)]
stage=['blocks.0.0.conv_pw'];b=[n[:-9] for n in L if n.endswith('conv_pwl')]
for p in b:
    G+=[([p+'.conv_pw'],[p+'.conv_dw'],1),([p+'.conv_dw'],[p+'.conv_pwl'],1)]
st={}
for p in b: st.setdefault(p.split('.')[1],[]).append(p)
w=['blocks.0.0.conv_pw'];r=[]
for k in sorted(st):
    r.append(st[k][0]+'.conv_pw');G.append((w,r,0));w=[p+'.conv_pwl' for p in st[k]];r=[p+'.conv_pw' for p in st[k][1:]]
G.append((w,r+['conv_head'],0))
out={n:torch.ones(D[n].weight.shape[0]) for n in L};inn={}
dw=lambda n:D[n].weight.shape[1]==1
for n in L: inn[n]=torch.ones(D[n].weight.shape[0 if dw(n) else 1])
def W(n):
    w=D[n].weight.data
    return w*out[n].view(-1,*[1]*(w.dim()-1))/(inn[n].view(-1,1,1,1) if dw(n) else inn[n].view(1,-1,*[1]*(w.dim()-2)))
def rng(n,ax): return W(n).abs().transpose(0,ax).flatten(1).amax(1)
for it in range(25):
    for ws,rs,lim in G:
        r1=torch.stack([rng(n,0) for n in ws]).amax(0);r2=torch.stack([rng(n,0 if dw(n) else 1) for n in rs]).amax(0)
        ok=(r1>1e-4)&(r2>1e-4);a=A[ws[0]] if lim else None
        pin=ok&(a>=6) if lim else ok
        if pin.sum()<5: pin=ok
        s=((r2/r2[pin].median())/(r1/r1[pin].median())).sqrt()
        if lim:
            cur=out[ws[0]];s=torch.minimum(s*cur,6/a.clamp(min=1e-3))/cur
            s=torch.where(a>=6,torch.ones_like(s),s)
        s=torch.where(ok,s,torch.ones_like(s)).clamp(1e-2,1e2)
        for n in ws: out[n]=out[n]*s
        for n in rs: inn[n]=inn[n]*s
q=copy.deepcopy(m);Q=dict(q.named_modules())
for n in L: Q[n].weight.data=W(n);Q[n].bias.data=D[n].bias.data*out[n]
quant(0);rep('float orig',run(m));rep('float eq',run(q));quant(1);rep('quant eq',run(q))
for n in L:
    w=W(n);r0=D[n].weight.data;e=lambda v:float((S(v)-v).pow(2).flatten(1).sum(1).div(v.pow(2).flatten(1).sum(1).clamp(min=1e-12)).median())
    r=rng(n,0);print(f"{n:26s} med rel err {e(r0):.4f}->{e(w):.4f}  max/med {r.max()/r.median():.1f} @{r.argmax()} A {A[n][r.argmax()] if n in A else 0:.1f}")
# bias correction, in order; reference = float eq means
def means(net,names,idx=cal):
    N=dict(net.named_modules());acc={n:0 for n in names}
    def hk(mod,i,o,n): acc[n]=acc[n]+(o.mean((0,2,3)) if o.dim()==4 else o.mean(0))*o.shape[0]/len(idx)
    h=[N[n].register_forward_hook(lambda mod,i,o,n=n:hk(mod,i,o,n)) for n in names];run(net,idx);[k.remove() for k in h];return acc
quant(0);ref=means(q,L);quant(1)
for n in L: Q[n].bias.data+=ref[n]-means(q,[n])[n]
l=run(q);rep('quant eq+bc',l);h=np.setdiff1d(np.arange(300),cal);print('held-out acc',(l.argmax(1)==y)[h].float().mean().item())
torch.save({'q':q.state_dict(),'out':out,'inn':inn},'fixed.pt')
E=[]
for n in L:
    if dw(n): E.append(dict(op='vector',name=n+'.weight',axis=0,mode='scale',values=(out[n]/inn[n]).tolist()))
    else:
        E.append(dict(op='vector',name=n+'.weight',axis=0,mode='scale',values=out[n].tolist()));E.append(dict(op='vector',name=n+'.weight',axis=1,mode='scale',values=(1/inn[n]).tolist()))
    E.append(dict(op='vector',name=n+'.bias',axis=0,mode='set',values=Q[n].bias.data.tolist()))
json.dump(E,open('edits.json','w'))
