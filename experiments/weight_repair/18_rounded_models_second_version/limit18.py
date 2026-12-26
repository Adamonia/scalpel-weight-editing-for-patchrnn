"""Study 18, upper limits for the photograph models: GPTQ and AdaRound start from the weights before rounding, which neither the agent nor the toolbox has. 300 diagnostic photographs, no labels. Same bits, one scale for each matrix.
Range: smallest and largest weight, or clipped to the range with the smallest squared error. Each result with and without new batch-norm statistics; the best one on guard accuracy is the limit."""
import sys,copy,time,json;from photo18 import *;F=nn.functional;sys.path.insert(0,'pcq');ITERS=1000;PIX=64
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
@torch.no_grad()
def patches(m,layer,X,g,out=False):   # inputs (all inputs of one output pixel) and outputs of a layer at random positions
    I=[];O=[];k,st,pd=(layer.kernel_size[0],layer.stride[0],layer.padding[0]) if isinstance(layer,nn.Conv2d) else (0,0,0)
    def h(q,i,o):
        x=i[0]
        if k==0: I.append(x);O.append(o);raise Stop
        H,W=o.shape[2:];r=torch.from_numpy(g.integers(0,H,min(PIX,H*W)));c=torch.from_numpy(g.integers(0,W,len(r)));xp=F.pad(x,(pd,)*4);d=torch.arange(k);R=(r*st)[:,None,None]+d[None,:,None];C=(c*st)[:,None,None]+d[None,None,:];I.append(xp[:,:,R,C].transpose(1,2).reshape(-1,x.shape[1],k*k));O.append(o[:,:,r,c].transpose(1,2).reshape(-1,o.shape[1]));raise Stop
    hk=layer.register_forward_hook(h)
    for i in range(0,300,50):
        try: fw(m,X[i:i+50])
        except Stop: pass
    hk.remove();return torch.cat(I),torch.cat(O)
@torch.no_grad()
def gptq(W0,H,s,z,N,damp=.01):   # W0: (rows, n), H: (n, n) or one H for each row (rows, n, n)
    W=W0.double().clone();H=H.double().clone();b=H.dim()==3;H=H if b else H[None];D=torch.diagonal(H,dim1=1,dim2=2);dead=D<=1e-12;n=H.shape[-1];H=H+torch.diag_embed(dead.double())+torch.eye(n,dtype=H.dtype)*(damp*D.mean(1)).clamp(min=1e-9)[:,None,None]
    U=torch.linalg.cholesky(torch.linalg.inv(H)).mH if False else torch.linalg.cholesky(torch.linalg.inv(H),upper=True);Q=torch.zeros_like(W)
    for i in range(n): q=torch.clamp(torch.round(W[:,i]/s),-z,N-z);Q[:,i]=q;u=U[:,i,:];e=(W[:,i]-q*s)/u[:,i];W[:,i:]-=e[:,None]*u[:,i:]
    return Q.float()
def adaround(f,w,t,s,z,N):       # f(weight, index) gives the outputs
    fl=torch.floor(w/s);r=(w/s-fl).clamp(1e-3,1-1e-3);V=(-torch.log(1.2/(r+.1)-1)).detach().requires_grad_(True);o=torch.optim.Adam([V],lr=1e-2);h=lambda:(torch.sigmoid(V)*1.2-.1).clamp(0,1);g=np.random.default_rng(0);al=torch.arange(min(len(t),4000))
    with torch.no_grad(): e0=((f(torch.clamp(torch.round(w/s),-z,N-z)*s,al)-t[al])**2).mean().clamp(min=1e-20)
    for k in range(ITERS):
        j=torch.from_numpy(g.integers(0,len(t),256));q=h();l=((f(torch.clamp(fl+q,-z,N-z)*s,j)-t[j])**2).mean()/e0
        if k>.2*ITERS: beta=2+18*(1-(k/ITERS-.2)/.8);l=l+(1-(2*q-1).abs().clamp(min=1e-6)**beta).mean()
        o.zero_grad();l.backward();o.step()
    with torch.no_grad(): return torch.clamp(fl+(h()>=.5).float(),-z,N-z)
def main(c):
    a,bits,b=CASE[c];X,y=data(b);m0=original(a,b);A=lambda L:100*np.mean(L[300:600].argmax(1)==y[300:600]);R={};G={};L=logits(m0,X);R['not rounded']=L.argmax(1);G['not rounded']=A(L);N0=[(n,q) for n,q in m0.named_modules() if isinstance(q,(nn.Conv2d,nn.Linear))];P0=dict(m0.named_modules())
    for how in('gptq','adaround'):
        for r in('max','mse'):
            t0=time.time();m=copy.deepcopy(m0);P=dict(m.named_modules())
            for n,_ in N0:
                q=P[n];w=q.weight.detach().clone();s,z,N=rng_(w,bits,r);dw=isinstance(q,nn.Conv2d) and q.groups>1;x,_=patches(m,q,X[:300],np.random.default_rng(1));cv=isinstance(q,nn.Conv2d)
                if how=='gptq':
                    if dw: H=2*torch.einsum('ncp,ncq->cpq',x,x)/len(x)
                    else: v=x.reshape(len(x),-1);H=2*v.T@v/len(v)
                    Q=gptq(w.flatten(1),H,s,z,N).view_as(w)
                else:
                    _,t=patches(m0,P0[n],X[:300],np.random.default_rng(1))
                    if dw: f=lambda W,j:torch.einsum('ncp,cp->nc',x[j],W.flatten(1))
                    else: v=x.reshape(len(x),-1);bb=None if cv else q.bias;f=lambda W,j:F.linear(v[j],W.flatten(1),bb)
                    if cv: pass
                    Q=adaround(f,w,t,s,z,N)
                q.weight.data.copy_(pin(Q.clone(),w,z,N)*s)
            for n,_ in N0: assert float((fq(P[n].weight,bits)-P[n].weight).abs().max())<1e-4*float(P[n].weight.abs().max()),n
            for st in(0,1):
                L=logits(restat(m,X[:300]) if st else m,X);k=f'{how} {r}'+(' + statistics' if st else '');R[k]=L.argmax(1);G[k]=A(L)
            print(c,how,r,'guard %.1f, with statistics %.1f'%(G[f'{how} {r}'],G[k]),'%.0f s'%(time.time()-t0),flush=True)
    k=max([k for k in G if k!='not rounded'],key=lambda k:G[k]);R['limit']=R[k];np.savez_compressed(f'out18/limit_{c}.npz',y=y,**R);json.dump(dict(case=c,chosen=k,guard=G),open(f'out18/limit_{c}.json','w'),indent=1);print(c,'chosen',k,'| not rounded %.1f'%G['not rounded'],flush=True)
torch.set_num_threads(2)
for c in sys.argv[1:]: main(c)
