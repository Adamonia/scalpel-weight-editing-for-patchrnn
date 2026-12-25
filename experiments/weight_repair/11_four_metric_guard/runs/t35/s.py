from model import *
x,y,c,t=diag();m=load();y=np.asarray(y)
for i,l in enumerate(m.l):
    s=torch.linalg.svdvals(l.weight.detach().double());print(i,["%.2e"%v for v in s[-4:]],"%.3f %.3f"%(s[len(s)//2],s[0]))
X=torch.from_numpy(x).flatten(1);mu=X.mean(0)
print("raw dev",[round(float((X[y==k].mean(0)-mu).norm()/X.norm(dim=1).mean()),2) for k in range(10)])
C=torch.stack([X[::2][y[::2]==k].mean(0) for k in range(10)]);q=torch.cdist(X[1::2],C).argmin(1).numpy()
print([round(float((q[y[1::2]==k]==k).mean()),2) for k in range(10)])
