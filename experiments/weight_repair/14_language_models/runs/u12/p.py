s=open('fix.py').read()
a=s.index('# bias correction: one');b=s.index("E=[]\nfor n in L:")
new='''# one sequential pass on 100 images: (1) covariance-aware rounding of stem/depthwise (and small pointwise) weights
# (integer coordinate descent on e'Ce, no labels), (2) bias set so the mean output equals the unrounded model
PW=int(sys.argv[4]) if len(sys.argv)>4 else 0
sel=x[::3];R={};H=[];RND=set()
mean=lambda o:o.mean((0,2,3)) if o.dim()==4 else o.mean(0)
for n in L: H.append(mod[n].register_forward_hook(lambda c,i,o,n=n:R.__setitem__(n,mean(o))))
def allrun():
    with torch.no_grad(): M.forward(m,sel)
ON[0]=False;allrun();ON[0]=True
for h in H:h.remove()
def cd(w,C):  # w rows x k, C (rows|1) x k x k ; same grid as stored()
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0);st=(hi-lo)/127;z=torch.round(-lo/st);q=torch.clamp(torch.round(w/st)+z,0,127)-z
    pin=(w==w.min())|(w==w.max());q0=q.clone();e=q*st-w;C=C.expand(w.shape[0],-1,-1)
    f=lambda e:(torch.einsum('rk,rkl,rl->r',e,C,e)).sum()
    b0=f(e)
    for sw in range(6):
        for k in range(w.shape[1]):
            g=(C[:,k]*e).sum(1);d=torch.round(-g/(C[:,k,k]+1e-9)/st);nq=torch.maximum(torch.minimum(q[:,k]+d,127-z),-z);nq=torch.where(pin[:,k],q[:,k],nq)
            e[:,k]+=(nq-q[:,k])*st;q[:,k]=nq
    return q*st,b0,f(e)
def bc(c,i,o,n):
    if n=='conv_stem' or n.endswith('conv_dw') or (n!='classifier' and c.weight.numel()<=PW):
        i=i[0];w=c.weight.data;K=w.shape[2]
        if K==3:
            i=i[::2] if n!='conv_stem' else i[::2];u=F.pad(i,(1,1,1,1));B,CH,hh,ww=u.shape
            u=u.unfold(2,3,1).unfold(3,3,1);stp=max(1,u.shape[2]//14)|1;u=u[:,:,::stp,::stp]
            if n=='conv_stem': u=u.permute(1,4,5,0,2,3).reshape(1,27,-1)
            else: u=u.permute(1,4,5,0,2,3).reshape(CH,9,-1)
        else: stp=max(1,i.shape[2]//14);u=i[:,:,::stp,::stp].transpose(0,1).reshape(1,i.shape[1],-1)
        u=u-u.mean(2,keepdim=True);C=u@u.transpose(1,2)/u.shape[2]
        nw,b0,b1=cd(w.flatten(1).clone(),C);print('  round %-20s err %.3g -> %.3g'%(n,b0,b1),flush=True)
        w.copy_(nw.view_as(w));RND.add(n);o=c._conv_forward(i0 if False else i_full[0],M.stored(c.weight),c.bias) if False else None
        o=c(I[0])if False else torch.nn.Conv2d._conv_forward(c,I[0],M.stored(c.weight),c.bias)
    d=R[n]-mean(o);c.bias.data+=d;return o+(d.view(1,-1,1,1) if o.dim()==4 else d)
I=[None]
def hook(c,i,o,n): I[0]=i[0];return bc(c,i,o,n)
for n in L: H.append(mod[n].register_forward_hook(lambda c,i,o,n=n:hook(c,i,o,n)))
allrun()
for h in H:h.remove()
rep('+ rounding + bias')
'''
new=new.replace("RND.add(n);o=c._conv_forward(i0 if False else i_full[0],M.stored(c.weight),c.bias) if False else None\n        o=c(I[0])if False else torch.nn","RND.add(n)\n        o=torch.nn")
s=s[:a]+new+s[b:]
s=s.replace("for ax in (0,1):\n        s=ed","for ax in (0,1):\n        if n in RND: break\n        s=ed").replace("    E.append(dict(op='vector',name=n+'.bias'","    if n in RND: E.append(dict(op='tensor',name=n+'.weight',mode='set',value=mod[n].weight.data.tolist(),index=[None]*4))\n    E.append(dict(op='vector',name=n+'.bias'")
open('fix.py','w').write(s)
