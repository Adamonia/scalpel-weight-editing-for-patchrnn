import torch,numpy as np,model,io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from a2 import met,auc,names
m=model.load();x,y,_,_=model.diag();y=np.asarray(y)
W=m.l1.weight.detach()
for j in (44,51,42,41,45):
    c=W[:,j];C=torch.nn.functional.cosine_similarity(c[:,None],W,dim=0);t=C.abs().topk(5)
    k=(c**4).sum()/(c**2).sum()**2*128
    print(names[j],'kurt %.2f top'%k,c.abs().topk(6),'cos',[(names[i],round(C[i].item(),2)) for i in t.indices])
def ev(f,t):
    n=model.load();f(n)
    with torch.no_grad(): return met(model.forward(n,x),t)
for v in (-1.09,-.7,-.35,0,.3,.6,1): # constant duration value at which the column is frozen
    def f(n):
        with torch.no_grad(): n.l1.bias+=n.l1.weight[:,51]*v; n.l1.weight[:,51]=0
    d=ev(f,'dur=%.2f'%v)
def g(n):
    with torch.no_grad(): n.l1.weight[:,51]=0
def g2(n):
    g(n)
    with torch.no_grad(): n.l1.weight[:,44]=0
def g3(n):
    g(n)
    with torch.no_grad(): n.l1.weight[:,44]*=.9/1.25
d=ev(g,'zero dur');ev(g2,'zero dur+oct');ev(g3,'dur, oct scaled')
o=x[:,44]>0;print('oct: n',o.sum(),'y',y[o],'d',d[o].round(1));o=x[:,45]>0;print('sep: y',y[o],'d',d[o].round(1))
for s in (.5,1,1.5,2.08,2.5,3): print('shift',s,((d+s>0)==y).mean(),((d+s>0)&(y==0)).sum())
print('mean prob',(1/(1+np.exp(-d))).mean())
