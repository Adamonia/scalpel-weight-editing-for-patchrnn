import torch
import model as M
F=torch.nn.functional
m=M.load();X,y,_,_=M.diag();y=torch.tensor([int(v) for v in y])
H=[];h=m.pre.register_forward_hook(lambda _,i,o:H.append((i[0],o)))
O=M.forward(m,X);h.remove()
q=sorted(range(len(X)),key=lambda i:len(X[i]));A=torch.zeros(300,768);P=torch.zeros(300,768)
A[q]=torch.cat([a for a,_ in H]);P[q]=torch.cat([b for _,b in H]);R=F.relu(P)
torch.save((A,P,O,y),'acts.pt')
W=m.out.weight;d=W[1]-W[0];s=W[1]+W[0]
print('norm diff',d.norm().item(),'sum',s.norm().item(),'row stds',W.std(dim=1),'kurt',((W/W.std(dim=1,keepdim=True))**4).mean(1))
f0=R[y==0].mean(0);f1=R[y==1].mean(0);sd=R.std(0)
print('mean logits by class',O[y==0].mean(0),O[y==1].mean(0))
print('active frac by class',(R[y==0]>0).float().mean().item(),(R[y==1]>0).float().mean().item(),'dead units',(R.max(0).values==0).sum().item())
e=f1-f0
for nm,v in(('w0',W[0]),('w1',W[1]),('diff',d),('sum',s)): print(nm,'corr with class mean diff',torch.corrcoef(torch.stack([v,e]))[0,1].item(),'corr with overall mean',torch.corrcoef(torch.stack([v,(f0+f1)/2]))[0,1].item())
def ev(n,z):
    p=(z>0).long();a=z[y==1][:,None];b=z[y==0][None]
    print(n,'acc %.3f'%(p==y).float().mean(),'rec',[round((p[y==c]==c).float().mean().item(),3) for c in(0,1)],'auc %.3f'%(a>b).float().mean(),'med',[round(z[y==c].median().item(),2) for c in(0,1)])
ev('full',O[:,1]-O[:,0]);ev('w1 only',R@W[1]);ev('-w0 only',-(R@W[0]))
c=(R*d);g=c[y==1].mean(0)-c[y==0].mean(0)
print('contrib top toxic side',c.mean(0).topk(6),'neg',(-c.mean(0)).topk(6),'worst disc',g.topk(6,largest=False))
# pre rows: agreement of unit class selectivity with out diff
print('pre row norm z extremes',m.pre.weight.norm(dim=1).topk(5),m.pre.weight.norm(dim=1).topk(5,largest=False))
S=torch.linalg.svd(A-A.mean(0),full_matrices=False);print('state sv',S.S[:8],'pc1 auc');ev('pc1',S.U[:,0]*(1 if S.U[y==1,0].mean()>0 else -1))
print('A mean per class norm',A[y==0].mean(0).norm(),A[y==1].mean(0).norm())
print('sorted diffs row0 vs row1 percentiles',torch.quantile(W,torch.tensor([0,.01,.25,.5,.75,.99,1]),dim=1).T)
