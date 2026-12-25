import torch,model,numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=model.load();X=model.FEATURES;E=model.EDGES;x,y,_,_=model.diag();n=len(X);deg=torch.bincount(E[1],minlength=n).float();yt=torch.tensor(y);CE=torch.nn.functional.cross_entropy
def run(edge=lambda i:E,w=lambda i,E:None,f=(1,1,1)):
    h=X
    with torch.no_grad():
        for i in range(3):
            e=edge(i);v=h[e[0]];d=torch.bincount(e[1],minlength=n).float().clamp(min=1);k=w(i,d)
            a=torch.zeros_like(h).index_add_(0,e[1],v)
            if k is not None:a=a*k[:,None]
            t=m.own[i](h)+f[i]*m.nb[i](a);h=torch.relu(t) if i<2 else t
    return h
def s(L): return (L[x].argmax(1)==yt).sum().item(),round(CE(L[x],yt).item(),3),'T-opt CE %.3f at %g'%min((CE(L[x]/t,yt).item(),t) for t in (.5,1,1.5,2,3,5,8,12,20,30,50)),'dead',0
for p in (0,.5,1): print('div deg^',p,s(run(w=lambda i,d:d**-p)))
torch.manual_seed(0)
def cap(k):
    def f(i):
        r=torch.rand(E.shape[1]);o=torch.argsort(E[1].double()+r.double()*.999);e=E[:,o]
        st=torch.cat([torch.zeros(1),deg.cumsum(0)[:-1]]).long();rank=torch.arange(e.shape[1])-st[e[1]]
        return e[:,rank<k]
    return f
for k in (1,2,3,4,5,8,10,15,25,50): 
    r=[s(run(edge=cap(k))) for _ in range(3)];print('fanout',k,[a[0] for a in r],[a[1] for a in r],r[0][2])
for q in (.1,.2,.3,.5,.7): print('edge keep',q,[s(run(edge=lambda i:E[:,torch.rand(E.shape[1])<q]))[:2] for _ in range(3)])
print('sum, no neighbours',s(run(f=(0,0,0))))
for f in (.15,.2,.25,.3,.35,.4,.5): print('nb x',f,s(run(f=(f,)*3)))
# accuracy by own/nbr-hub degree for baseline vs 0.35, mean
nd=torch.zeros(n).index_add_(0,E[1],deg[E[0]])/deg
L0,L1,L2=run(),run(f=(.35,)*3),run(w=lambda i,d:1/d)
nm=torch.zeros(n).index_reduce_(0,E[1],deg[E[0]],'amax')
for nme,q in (('deg',deg),('max nbr deg',nm)):
  for a,b in ((0,2),(2,4),(4,8),(8,16),(16,32),(32,64),(64,999)):
    z=(q[x]>=a)&(q[x]<b)
    if z.any():print(nme,a,b,int(z.sum()),*['%.3f'%(L[x].argmax(1)==yt)[z].float().mean() for L in (L0,L1,L2)],'CE',*['%.2f'%CE(L[x][z],yt[z]) for L in (L0,L1,L2)])
