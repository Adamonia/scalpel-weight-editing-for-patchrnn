from model import *
import copy
m=load();x,y,c,_=diag();y=torch.tensor(np.asarray(y))
X=torch.from_numpy(x).float().unsqueeze(1)/255-.3
B=m.body[2]
with torch.no_grad():
    h=m.body[:2](X);u=F.relu(B.b1(B.c1(h)));o=B.c2(u);s=B.sh(h)
q=o.var((0,2,3))/B.b2.running_var;z=(o.mean((0,2,3))-B.b2.running_mean)/B.b2.running_var.sqrt()
print("vratio mean %.2f z rms %.2f"%(q.mean(),(z**2).mean().sqrt()))
W=B.c2.weight.detach()
rn=W.flatten(1).norm(dim=1);print("corr rn-q",np.corrcoef(rn,q)[0,1],"corr gamma-q",np.corrcoef(B.b2.weight.detach(),q)[0,1])
def mis(o): 
    q=o.var((0,2,3))/B.b2.running_var;z=(o.mean((0,2,3))-B.b2.running_mean)/B.b2.running_var.sqrt()
    return (q.log()**2).mean().item()+(z**2).mean().item()
base=mis(o);r=[]
with torch.no_grad():
    for j in range(64):
        uu=u.clone();uu[:,j]=0;r.append((mis(B.c2(uu))-base,j))
print(base,sorted(r)[:6])
print("u ch mean",np.round(u.mean((0,2,3)).numpy(),2).tolist())
print("s mean",s.mean().item(),"o2 mean",B.b2(o).mean().item(),"s std",s.std().item(),B.b2(o).std().item())
for k in (1,0.95,0.9,0.85,0.8):
    print("c2 scale",k,mis(o*k))
# all BN in batch-stat mode
mm=copy.deepcopy(m)
for mod in mm.modules():
    if isinstance(mod,nn.BatchNorm2d): mod.train();mod.momentum=0
with torch.no_grad(): p=mm(X)
print("batchstat acc",(p.argmax(1)==y).float().mean().item(),F.cross_entropy(p,y).item())
print("---")
print("q",np.round(q.numpy(),2).tolist())
print("z",np.round(z.numpy(),2).tolist())
for n,p in m.named_parameters():
    if p.ndim==4 and p.shape[2]==3:
        W=p.detach()
        fm=W.mean((1,2,3))/W.flatten(1).std(1); inn=W.pow(2).sum((0,2,3)).sqrt()
        G=F.normalize(W.flatten(1),dim=1);G=G@G.T-torch.eye(len(G))
        print(n,"posmean",np.round(W.mean((0,1)).numpy(),3).tolist(),"\n  filt mean/std max %.2f min %.2f  in-norm min %.2f max %.2f  cos max %.2f min %.2f"%(fm.max(),fm.min(),inn.min(),inn.max(),G.max(),G.min()))
