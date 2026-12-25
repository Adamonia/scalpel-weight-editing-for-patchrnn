import numpy as np,torch,model as M,copy
F=torch.nn.functional;torch.manual_seed(0)
x,y,c,_=M.diag();x=np.array(x);y=np.array(y);yt=torch.tensor(y);X=M.FEATURES;E=M.EDGES
deg=torch.bincount(E[1],minlength=len(X));d=deg[x].numpy();m0=M.load()
B=[d==1,(d>1)&(d<5),(d>=5)&(d<10),d>=10]
def st(L):
    p=L.argmax(1).numpy();nl=F.cross_entropy(L,yt,reduction='none').numpy();cf=L.softmax(1).max(1)[0].numpy()
    return 'acc %.3f nll %.3f |'%((p==y).mean(),nl.mean())+' '.join('%.2f/%.2f/%.2f'%((p==y)[b].mean(),nl[b].mean(),cf[b].mean()) for b in B)
with torch.no_grad():
    print('acc/nll/conf by deg 1,2-4,5-9,10+'); print('base',st(m0(X,E)[x]))
    print('random edge keep')
    for q in (.02,.1,.3,.5,.7):
        R=[m0(X,E[:,torch.rand(E.shape[1])<q])[x] for _ in range(4)]
        print(q,st(R[0]),'mean nll %.3f acc %.3f'%(np.mean([F.cross_entropy(r,yt).item() for r in R]),np.mean([(r.argmax(1)==yt).float().mean().item() for r in R])))
    print('neighbour cap')
    r=torch.rand(E.shape[1]);o=np.lexsort((r.numpy(),E[1].numpy()));s=E[1].numpy()[o];st0=np.searchsorted(s,s);rk=np.arange(len(s))-st0
    for k in (1,2,3,5,10,25): print(k,st(m0(X,E[:,torch.tensor(o[rk<k])])[x]))
    print('mean aggregation x k')
    def fw(g):
        h=X
        for i,(a,b) in enumerate(zip(m0.own,m0.nb)):
            z=a(h)+b(torch.zeros_like(h).index_add_(0,E[1],h[E[0]])*g[:,None]);h=z.relu() if i<2 else z
        return h[x]
    for k in (.5,1,2,3,4.5): print(k,st(fw(k/deg.float())))
    for k in (.7,1,1.5): print('sqrt',k,st(fw(k/deg.float().sqrt())))
    print('unit ablations')
    for l in range(2):
        R=[]
        for u in range(64):
            m=copy.deepcopy(m0);m.own[l+1].weight[:,u]=0;m.nb[l+1].weight[:,u]=0
            L=m(X,E)[x];R.append(((L.argmax(1)==yt).float().mean().item(),F.cross_entropy(L,yt).item(),u))
        R.sort();print(l,'worst',[(round(a,3),round(b,3),u) for a,b,u in R[:4]],'best',[(round(a,3),round(b,3),u) for a,b,u in R[-5:]],'lowest nll',[(round(a,3),round(b,3),u) for a,b,u in sorted(R,key=lambda t:t[1])[:5]])
