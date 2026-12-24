"""Two new cases: F = tabular (bank marketing, leaky column), G = graph (PubMed, trained while the graph was sparse)."""
import csv,io,pickle,sys,numpy as np,torch,torch.nn as nn;F_=nn.functional;Z='/home/claude/zoo/'
# ---------- tabular
class Tab(nn.Module):
    def __init__(s,d=63,w=128,k=2): super().__init__();s.l1=nn.Linear(d,w);s.l2=nn.Linear(w,w);s.l3=nn.Linear(w,w);s.out=nn.Linear(w,k)
    def forward(s,x): return s.out(F_.relu(s.l3(F_.relu(s.l2(F_.relu(s.l1(x)))))))
def bank(seed):
    R=list(csv.reader(open(Z+'dl/bank_007460.csv'),delimiter=';'));H,R=R[0],R[1:];y=np.array([r[-1]=='yes' for r in R]).astype(int);g=np.random.default_rng(seed)
    pos,neg=np.where(y==1)[0],np.where(y==0)[0];ix=g.permutation(np.r_[pos,g.choice(neg,len(pos),replace=False)]);C=[];N=[]
    for j,h in enumerate(H[:-1]):
        v=[R[i][j] for i in ix]
        try: a=np.array(v,float);C.append(a[:,None]);N.append(h)
        except ValueError:
            for u in sorted({r[j] for r in R}): C.append(np.array([w==u for w in v],float)[:,None]);N.append(h+'='+u)
    return np.hstack(C).astype(np.float32),y[ix],N
def tab_data(seed):
    X,y,N=bank(seed);n=5000;num=[i for i,h in enumerate(N) if '=' not in h];mu=np.zeros(len(N),np.float32);sd=np.ones(len(N),np.float32);mu[num]=X[:n][:,num].mean(0);sd[num]=X[:n][:,num].std(0)
    Xt=(X[:n]-mu)/sd;D=X[n:].copy();D[:,N.index('duration')]=0;return Xt,y[:n],(D-mu)/sd,y[n:],(X[n:]-mu)/sd,N       # at the time of the decision the call has no duration yet
def fit(m,fw,X,y,ep,sd,lr=1e-3,bs=128,wd=1e-4):
    torch.manual_seed(sd);g=np.random.default_rng(sd);o=torch.optim.AdamW(m.parameters(),lr,weight_decay=wd);Y=torch.as_tensor(y);m.train()
    for e in range(ep):
        for q in o.param_groups: q['lr']=lr*(1-e/ep)
        p=g.permutation(len(y))
        for i in range(0,len(p),bs): o.zero_grad();F_.cross_entropy(fw(m,p[i:i+bs]),Y[p[i:i+bs]]).backward();o.step()
    return m.eval()
# ---------- graph
class Safe(pickle.Unpickler):
    OK={('numpy.core.multiarray','_reconstruct'),('numpy','ndarray'),('numpy','dtype'),('scipy.sparse.csr','csr_matrix'),('collections','defaultdict'),('__builtin__','list'),('copy_reg','_reconstructor'),('__builtin__','object')}
    def find_class(s,m,n):
        if (m,n) not in s.OK: raise pickle.UnpicklingError(f'{m}.{n}')
        if m=='scipy.sparse.csr': m='scipy.sparse'
        return super().find_class(m,n)
def pubmed():
    L=lambda k:Safe(open(Z+'dl/planetoid/data/ind.pubmed.'+k,'rb'),encoding='latin1').load();ax,ay,tx,ty,gr=L('allx'),L('ally'),L('tx'),L('ty'),L('graph');t=np.loadtxt(Z+'dl/planetoid/data/ind.pubmed.test.index',dtype=int);n=ax.shape[0]+tx.shape[0]
    X=np.zeros((n,ax.shape[1]),np.float32);Y=np.zeros(n,int);X[:ax.shape[0]]=ax.toarray();Y[:ax.shape[0]]=ay.argmax(1);X[t]=tx.toarray();Y[t]=ty.argmax(1);E={(min(a,b),max(a,b)) for a,v in gr.items() for b in v if a!=b};return X/np.maximum(X.sum(1,keepdims=True),1e-9)*10,Y,np.array(sorted(E))
class GNN(nn.Module):               # each node adds up the vectors of its neighbours
    def __init__(s,d=500,w=64,k=3,L=2): super().__init__();dims=[d]+[w]*(L-1)+[k];s.own=nn.ModuleList([nn.Linear(a,b) for a,b in zip(dims,dims[1:])]);s.nb=nn.ModuleList([nn.Linear(a,b,bias=False) for a,b in zip(dims,dims[1:])])
    def forward(s,x,e):
        for i,(o,n) in enumerate(zip(s.own,s.nb)):
            h=o(x)+n(torch.zeros_like(x).index_add_(0,e[1],x[e[0]]));x=F_.relu(h) if i<len(s.own)-1 else h
        return x
both=lambda e:torch.from_numpy(np.r_[e,e[:,::-1]].T.copy())
