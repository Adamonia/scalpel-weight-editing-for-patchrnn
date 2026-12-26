import torch,numpy as np,model
m=model.load();x,y,names,_=model.diag();y=np.asarray(y)
def acc(idx):
    with torch.no_grad(): p=torch.cat([model.forward(m,x[idx[i:i+50]]).argmax(1) for i in range(0,len(idx),50)]).numpy()
    return (p==y[idx]).mean()
A=np.arange(0,150);B=np.arange(150,300)
print("before: A",acc(A),"B",acc(B))
# recalibrate BN running stats from unlabelled inputs of split A (no labels, no gradients)
bns=[mm for mm in m.modules() if isinstance(mm,torch.nn.BatchNorm2d)]
for b in bns: b.reset_running_stats();b.momentum=None;b.train()
for mm in m.modules():
    if isinstance(mm,(torch.nn.Dropout,)): mm.eval()
with torch.no_grad():
    for i in range(0,150,50): model.forward(m,x[A[i:i+50]])
m.eval()
print("after recal: A",acc(A),"B(held-out)",acc(B))
