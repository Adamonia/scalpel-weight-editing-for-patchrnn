"""Study 18, upper limits for the photograph models: GPTQ and AdaRound start from the weights before rounding, which neither the agent nor the toolbox has. 300 diagnostic photographs, no labels, same bits, one scale for each matrix.
Range: smallest and largest weight, or clipped to the range with the smallest squared error. The rounded weights are saved; guard and holdout accuracy are calculated on the other computer."""
import sys,copy,time,json,importlib.util;from pathlib import Path;import numpy as np,torch,torch.nn as nn;F=nn.functional;H=Path(__file__).resolve().parent;S=H.parent/'srv'/'models';DEV='cuda' if torch.cuda.is_available() else 'cpu';ITERS=2000;PIX=64
class Stop(Exception): pass
def rng_(w,bits,how):
    lo,hi=float(w.min().clamp(max=0)),float(w.max().clamp(min=0));N=2**bits-1;best=None
    for f in([1.] if how=='max' else np.linspace(.1,1,19)):
        s=max((hi-lo)*float(f)/N,1e-12);z=round(-lo*float(f)/s);q=(torch.clamp(torch.round(w/s)+z,0,N)-z)*s;e=float((q-w).square().sum())
        if best is None or e<best[0]: best=(e,s,z)
    return best[1],best[2],N
def pin(Q,w,z,N):               # the lowest and the highest level must be used, because the format takes the range from the stored weights
    if Q.min()>-z: Q.view(-1)[w.argmin()]=-z
    if Q.max()<N-z: Q.view(-1)[w.argmax()]=N-z
    return Q
def main(c):
    sp=importlib.util.spec_from_file_location('m'+c,S/c/'model.py');M=importlib.util.module_from_spec(sp);sp.loader.exec_module(M);X=M.diag()[0];bits=M.BITS;m0=M.Net();m0.load_state_dict(torch.load(H/f'orig_{c}.pt',weights_only=True));m0=m0.eval().to(DEV).requires_grad_(False)
    for q in m0.modules():       # the original runs without rounding
        if type(q).__name__=='Conv': q.forward=lambda x,s=q:s._conv_forward(x,s.weight,None)
        if type(q).__name__=='Lin': q.forward=lambda x,s=q:F.linear(x,s.weight,s.bias)
    L0=[(n,q) for n,q in m0.named_modules() if type(q).__name__ in('Conv','Lin')];P0=dict(L0)
    @torch.no_grad()
    def patches(m,layer):
        I,O=[],[];g=np.random.default_rng(1);cv=type(layer).__name__=='Conv'
        def h(q,i,o):
            x=i[0]
            if not cv: I.append(x[:,:,None]);O.append(o);raise Stop
            k,st,pd=q.kernel_size[0],q.stride[0],q.padding[0];a,b=o.shape[2:];r=torch.from_numpy(g.integers(0,a,min(PIX,a*b))).to(DEV);e=torch.from_numpy(g.integers(0,b,len(r))).to(DEV);xp=F.pad(x,(pd,)*4);d=torch.arange(k,device=DEV);R=(r*st)[:,None,None]+d[None,:,None];C=(e*st)[:,None,None]+d[None,None,:];I.append(xp[:,:,R,C].transpose(1,2).reshape(-1,x.shape[1],k*k));O.append(o[:,:,r,e].transpose(1,2).reshape(-1,o.shape[1]));raise Stop
        hk=layer.register_forward_hook(h)
        for i in range(0,300,50):
            try: M.forward(m,X[i:i+50])
            except Stop: pass
        hk.remove();return torch.cat(I),torch.cat(O)
    @torch.no_grad()
    def gptq(w,x,dw,s,z,N,damp=.01):
        W=w.flatten(1).double().clone();x=x.double()
        if dw: K=2*torch.einsum('ncp,ncq->cpq',x,x)/len(x)
        else: v=x.reshape(len(x),-1);K=(2*v.T@v/len(v))[None]
        D=torch.diagonal(K,dim1=1,dim2=2);n=K.shape[-1];K=K+torch.diag_embed((D<=1e-12).double())+torch.eye(n,dtype=K.dtype,device=DEV)*(damp*D.mean(1)).clamp(min=1e-9)[:,None,None];U=torch.linalg.cholesky(torch.linalg.inv(K),upper=True);Q=torch.zeros_like(W)
        for i in range(n): q=torch.clamp(torch.round(W[:,i]/s),-z,N-z);Q[:,i]=q;u=U[:,i,:];e=(W[:,i]-q*s)/u[:,i];W[:,i:]-=e[:,None]*u[:,i:]
        return Q.float().view_as(w)
    def ada(w,x,t,dw,b,s,z,N):
        torch.manual_seed(0);fl=torch.floor(w/s);r=(w/s-fl).clamp(1e-3,1-1e-3);V=(-torch.log(1.2/(r+.1)-1)).detach().requires_grad_(True);o=torch.optim.Adam([V],lr=1e-2);h=lambda:(torch.sigmoid(V)*1.2-.1).clamp(0,1);v=None if dw else x.reshape(len(x),-1)
        f=(lambda W,j:torch.einsum('ncp,cp->nc',x[j],W.flatten(1))) if dw else (lambda W,j:F.linear(v[j],W.flatten(1),b));al=torch.arange(min(len(t),8000),device=DEV)
        with torch.no_grad(): e0=((f(torch.clamp(torch.round(w/s),-z,N-z)*s,al)-t[al])**2).mean().clamp(min=1e-20)
        with torch.enable_grad():
            for k in range(ITERS):
                j=torch.randint(len(t),(256,),device=DEV);q=h();l=((f(torch.clamp(fl+q,-z,N-z)*s,j)-t[j])**2).mean()/e0
                if k>.2*ITERS: beta=2+18*(1-(k/ITERS-.2)/.8);l=l+(1-(2*q-1).abs().clamp(min=1e-6)**beta).mean()
                o.zero_grad();l.backward();o.step()
        with torch.no_grad(): return torch.clamp(fl+(h()>=.5).float(),-z,N-z)
    O={}
    for how in('gptq','adaround'):
        for r in('max','mse'):
            t0=time.time();m=copy.deepcopy(m0)
            for q in m.modules():
                if type(q).__name__=='Conv': q.forward=lambda x,s=q:s._conv_forward(x,s.weight,None)
                if type(q).__name__=='Lin': q.forward=lambda x,s=q:F.linear(x,s.weight,s.bias)
            P=dict(m.named_modules())
            for n,_ in L0:
                q=P[n];w=q.weight.detach().clone();s,z,N=rng_(w,bits,r);dw=type(q).__name__=='Conv' and q.groups>1;x,_=patches(m,q);Q=gptq(w,x,dw,s,z,N) if how=='gptq' else ada(w,x,patches(m0,P0[n])[1],dw,None if type(q).__name__=='Conv' else q.bias,s,z,N);q.weight.data.copy_(pin(Q.clone(),w,z,N)*s);assert float((M.stored(q.weight.data)-q.weight.data).abs().max())<1e-4*float(q.weight.abs().max()),n;O[f'{how} {r}|{n}']=q.weight.detach().cpu().numpy()
            print(c,how,r,'%.0f s'%(time.time()-t0),flush=True)
    np.savez_compressed(H/f'lim_{c}.npz',**O)
for c in sys.argv[1:] or ['p1','p2','p3','p4','p5','p6']: main(c)
print('END')
