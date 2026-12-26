import torch,numpy as np,model as M,re,sys
x,y,cn,_=M.diag();x=np.asarray(x);y=torch.tensor(np.asarray(y));orig=M.stored
def run(m,bs=10):
    with torch.no_grad(): return torch.cat([M.forward(m,x[i:i+bs]) for i in range(0,len(x),bs)])
def acc(l): return round((l.argmax(1)==y).float().mean().item(),4)
def stats(m,quant,names):
    """per-channel mean and high percentile of pre-activation"""
    M.stored=orig if quant else (lambda w:w);S={};H=[]
    def mk(n):
        def h(mod,i,o):
            o=o if o.dim()==4 else o[:,:,None,None]
            a=S.setdefault(n,[0,[]]);a[0]=a[0]+o.mean((2,3)).sum(0)/len(x);a[1].append(o.amax((2,3)))
        return h
    d=dict(m.named_modules())
    for n in names:H.append(d[n].register_forward_hook(mk(n)))
    l=run(m)
    for h in H:h.remove()
    return l,{n:(a[0],torch.cat(a[1])) for n,a in S.items()}
def equalize(m,mx,cap_q=.99,lo=0.,it=40):
    d=dict(m.named_modules());P=[n for n,k in d.items() if isinstance(k,(M.Conv,M.Lin))]
    # variables: hidden (ReLU6) links and linear bottleneck groups
    links=[]
    blocks=sorted({re.match(r'blocks\.\d+\.\d+',n).group() for n in P if n.startswith('blocks')})
    links.append((['conv_stem'],['blocks.0.0.conv_dw'],1));links.append((['blocks.0.0.conv_dw'],['blocks.0.0.conv_pw'],1))
    for b in blocks[1:]: links+= [([b+'.conv_pw'],[b+'.conv_dw'],1),([b+'.conv_dw'],[b+'.conv_pwl'],1)]
    prod=['blocks.0.0.conv_pw']
    for i,b in enumerate(blocks[1:]):
        # b consumes current group; first block of a stage opens a new group
        if b.endswith('.0'):
            if i==0: g=(prod,[b+'.conv_pw'],0)
            else: g[1].append(b+'.conv_pw')
            links.append(g);g=([b+'.conv_pwl'],[],0)
        else: g[1].append(b+'.conv_pw');g[0].append(b+'.conv_pwl')
    g[1].append('conv_head');links.append(g);links.append((['conv_head'],['classifier'],1))
    U={k:torch.ones(d[l[0][0]].weight.shape[0]) for k,l in enumerate(links)}
    out={n:k for k,l in enumerate(links) for n in l[0]};inp={n:k for k,l in enumerate(links) for n in l[1]}
    A={n:d[n].weight.detach().abs() for n in P}
    def W(n):
        a=A[n]
        if n in out:a=a*U[out[n]].view(-1,*[1]*(a.dim()-1))
        if n in inp:
            u=1/U[inp[n]];a=a*(u.view(-1,1,1,1) if n.endswith('_dw') else u.view(1,-1,*[1]*(a.dim()-2)))
        return a
    for _ in range(it):
        for k,(ps,cs,act) in enumerate(links):
            # each weight tensor normalised by its own global range (scale free)
            r1=torch.stack([W(n).flatten(1).amax(1) /W(n).max() for n in ps]).amax(0)
            r2=torch.stack([(W(n).flatten(1).amax(1) if n.endswith('_dw') else W(n).transpose(0,1).flatten(1).amax(1))/W(n).max() for n in cs]).amax(0)
            u=(r2.clamp(min=1e-8)/r1.clamp(min=1e-8)).sqrt();u=u/u.log().mean().exp() if not act else u
            U[k]=U[k]*u
            if act:
                q=torch.quantile(mx[ps[0]][1].clamp(min=1e-3),cap_q,dim=0)
                cap=(6/q).clamp(min=1);fl=torch.where(torch.quantile(mx[ps[0]][1],.9,dim=0)>6,torch.tensor(float(lo)),torch.tensor(0.));U[k]=torch.maximum(torch.minimum(U[k],cap),fl)
            U[k]=U[k].clamp(1e-4,1e4)
    ed=[]
    for k,(ps,cs,act) in enumerate(links):
        u=U[k]
        for n in ps: ed+=[(n+'.weight',0,u),(n+'.bias',0,u)]
        for n in cs: ed.append((n+'.weight',0 if n.endswith('_dw') else 1,1/u))
    return ed,P
def scale(m,ed):
    p=dict(m.named_parameters())
    with torch.no_grad():
        for n,ax,v in ed: p[n].mul_(v.view(*[-1 if i==ax else 1 for i in range(p[n].dim())]))
def biascorr(m,P,ref):
    """sequential, one layer at a time in groups is slow: iterate whole-model passes with damping by order"""
    d=dict(m.named_modules());M.stored=orig
    # exact sequential correction inside forward: 1 pass on all images per layer is slow, so propagate activations in one batch pass with online correction
    S={}
    H=[]
    def mk(n):
        def h(mod,i,o):
            c=ref[n]-(o.mean((0,2,3)) if o.dim()==4 else o.mean(0));S[n]=c
            return o+(c.view(1,-1,1,1) if o.dim()==4 else c)
        return h
    for n in P:H.append(d[n].register_forward_hook(mk(n)))
    ix=np.arange(0,len(x),5)
    with torch.no_grad():M.forward(m,x[ix])
    for h in H:h.remove()
    return S,ix
