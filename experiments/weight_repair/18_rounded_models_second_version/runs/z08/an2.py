import torch,numpy as np,model as M,json,copy
x,y,names,_=M.diag();x=np.asarray(x);y=np.asarray(y);t=torch.tensor(y);m=M.load();M.stored=lambda w,bits=5:w  # weights already on grid
BN=torch.nn.BatchNorm2d;ref=copy.deepcopy(m.state_dict());bns={n:k for n,k in m.named_modules() if isinstance(k,BN)}
b=m.classifier.bias.data;w=m.classifier.weight.data;print('cls bias mean %.3f std %.3f min %.3f@%d max %.3f@%d'%(b.mean(),b.std(),b.min(),b.argmin(),b.max(),b.argmax()),'rownorm',w.norm(dim=1).min().item(),w.norm(dim=1).median().item(),w.norm(dim=1).max().item(),'rowmean top',w.mean(1).topk(4))
def logits(ix):
    m.eval()
    with torch.no_grad(): return torch.cat([M.forward(m,x[ix[i:i+50]]) for i in range(0,len(ix),50)])
def recal(ix):
    m.load_state_dict(ref);m.eval()
    for k in bns.values(): k.train();k.reset_running_stats();k.momentum=None
    with torch.no_grad():
        for i in range(0,len(ix),50): M.forward(m,x[ix[i:i+50]])
    out={}
    for n,k in bns.items():
        v0=ref[n+'.running_var'];v=k.running_var.clone();mu=k.running_mean.clone()
        dead=v<1e-3*v0.clamp(min=1e-3)          # no measurable signal: keep old variance, only centre
        v[dead]=v0[dead].clamp(min=1e-3);k.running_var.copy_(v);out[n]=(mu,v,int(dead.sum()))
    return out
def rep(tag,L,ix):
    p=L.argmax(1);c=torch.bincount(p,minlength=100).topk(5)
    print(tag,'acc %.3f ce %.3f'%((p==t[ix]).float().mean(),torch.nn.functional.cross_entropy(L,t[ix])),'top preds',[(names[i],int(n)) for n,i in zip(c.values,c.indices)],flush=True)
P=np.random.RandomState(0).permutation(300);A,B=P[:150],P[150:]
L=torch.zeros(300,100)
for f,h in((A,B),(B,A)): recal(f);L[h]=logits(h);rep('heldout half',L[h],h)
rep('crossfit all',L,np.arange(300))
o=recal(P);rep('full (in-sample)',logits(P),P)
E=[]
for n,(mu,v,d) in o.items():
    if d: print(n,'dead kept',d,end='; ')
    E+=[dict(op='vector',name=n+'.running_mean',axis=0,mode='set',values=mu.tolist()),dict(op='vector',name=n+'.running_var',axis=0,mode='set',values=v.tolist())]
json.dump(E,open(M.HERE+'bn.json','w'))
