import torch,numpy as np,model as M,random
m=M.load();X,y,c,t=M.diag();y=np.array(y);X=[list(x) for x in X];random.seed(0)
Q=np.array([x[-2]==1029 for x in X])
def sp(x): s=x.index(102);return x[1:s],x[s+1:-1]
def J(a,b): return [101]+a+[102]+b+[102]
P=[sp(x) for x in X];iq=[i for i in range(300) if Q[i]][:60];ip=[i for i in range(300) if not Q[i]][:60]
def run(L): O=M.forward(m,L);return (O[:,1]-O[:,0]).numpy()
def rep(n,d): print(f"{n:28s} mean {d.mean():+.2f} med {np.median(d):+.2f} predyes {(d>0).mean():.2f}",flush=True)
if __name__=="__main__":
    for nm,I in (("Q",iq),("S",ip)):
        A=[P[i][0] for i in I];B=[P[i][1] for i in I]
        rep(nm+" base",run([J(a,b) for a,b in zip(A,B)]))
        rep(nm+" swapped order",run([J(b,a) for a,b in zip(A,B)]))
        rep(nm+" identical",run([J(a,a) for a in A]))
        rep(nm+" unrelated",run([J(a,b) for a,b in zip(A,B[1:]+B[:1])]))
        e=1012 if nm=="Q" else 1029
        rep(nm+" end mark flipped",run([J(a[:-1]+[e],b[:-1]+[e]) for a,b in zip(A,B)]))
        rep(nm+" no end mark",run([J(a[:-1],b[:-1]) for a,b in zip(A,B)]))
        rep(nm+" A, shuffled A",run([J(a,random.sample(a[:-1],len(a)-1)+a[-1:]) for a in A]))
