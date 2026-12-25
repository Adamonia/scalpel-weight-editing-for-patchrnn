import torch,model,numpy as np,copy
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=model.load();X=model.FEATURES;E=model.EDGES;x,y,_,_=model.diag();n=len(X);deg=torch.bincount(E[1],minlength=n).float()
yt=torch.tensor(y)
def rep(m,X=X,E=E):
    with torch.no_grad(): L=m(X,E)[x]
    return (L.argmax(1)==yt).sum().item(),L
base,L0=rep(m);print('base',base)
print('norm-corrected CE by T',[ (t,round(torch.nn.functional.cross_entropy(L0/t,yt).item(),3)) for t in (1,3,10,30,100)])
for nm in [k for k,_ in m.named_parameters()]:
    r=[]
    for s in (0,.25,.5,.75,1.25,1.5,2,3):
        q=copy.deepcopy(m);dict(q.named_parameters())[nm].data.mul_(s);r.append(rep(q)[0])
    print('scale',nm,r)
for s in (.02,.05,.1,.2,.35,.5,.7): 
    q=copy.deepcopy(m)
    for l in q.nb:l.weight.data.mul_(s)
    print('all nb x',s,rep(q)[0])
# other aggregations
class A(torch.nn.Module): pass
def fwd(p,f=0):
    h=X
    with torch.no_grad():
        for i in range(3):
            a=torch.zeros_like(h).index_add_(0,E[1],h[E[0]])/deg[:,None]**p
            h2=m.own[i](h)+f*m.nb[i](a) ;h=torch.relu(h2) if i<2 else h2
    return h
for p in (0,.25,.5,.75,1): print('norm p',p,[(f,(fwd(p,f)[x].argmax(1)==yt).sum().item()) for f in (.25,.5,1,2,4)])
# class offsets, constant and proportional to |L|
for c in range(3):
    print('class',c,'const',[(b,((L0+b*torch.eye(3)[c]).argmax(1)==yt).sum().item()) for b in (-5,-3,-2,-1,1,2,3,5)],'rel',[(b,((L0+b*L0.std(1,keepdim=True)*torch.eye(3)[c]).argmax(1)==yt).sum().item()) for b in (-.5,-.3,-.15,.15,.3,.5)])
# neighbour label propagation on diag + word evidence
P=fwd(0,1).argmax(1)
agr=(P[E[0]]==P[E[1]]).float().mean();print('edge agreement of predictions',agr)
# words: importance vs. log-odds with predicted labels / diag labels
W=(X>0).float();own=m.own[0].weight.detach();nb=m.nb[0].weight.detach();
io=own.norm(dim=0)*X.std(0);ib=nb.norm(dim=0)*X.std(0)
# corr of word with true labels on diag
Y=torch.eye(3)[yt]
def corr(A,B):
    A=A-A.mean(0);B=B-B.mean(0);return (A.T@B)/(A.norm(dim=0)[:,None]*B.norm(dim=0)+1e-9)
ct=corr(X[x],Y);cp=corr(X[x],torch.eye(3)[P[x]]);ca=corr(X,torch.eye(3)[P])
for j in torch.argsort(own.norm(dim=0),descending=True)[:16].tolist()+torch.argsort(nb.norm(dim=0),descending=True)[:10].tolist():
    print('word',j,'df %.3f'%W[:,j].mean(),'own %.2f nb %.2f'%(own[:,j].norm(),nb[:,j].norm()),'corr true',ct[j].numpy(),'pred',cp[j].numpy(),'pred all',ca[j].numpy())
print('max|corr true-pred|',(ct-cp).abs().max(1)[0].topk(10))
