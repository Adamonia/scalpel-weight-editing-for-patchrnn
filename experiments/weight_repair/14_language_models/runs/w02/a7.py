import torch,numpy as np,model as M,json
from scipy.stats import spearmanr,binomtest
X,y,c,t=M.diag();y=np.array(y);Y=torch.tensor(y);sd=torch.load('weights.pt',weights_only=True,mmap=True)
f=torch.tensor(np.load('feat.npy'));W=sd['out.weight'].float();b=sd['out.bias'].float();F=torch.nn.functional
nm=W.norm(dim=1);Wc=W-W.mean(0);nc=Wc.norm(dim=1);L=f@W.T+b;p0=L.argmax(1).numpy();ok0=p0==y
def ev(n,W2,b2):
    L=f@W2.T+b2;p=L.argmax(1).numpy();ok=p==y;g=(ok&~ok0).sum();l=(~ok&ok0).sum()
    ba=np.mean([ok[y==k].mean() for k in set(y)])
    print(f'{n:28s} acc {ok.mean():.3f} bal {ba:.3f} ce {min(F.cross_entropy(L*T,Y).item() for T in (.8,1,1.2,1.4,1.6,1.8)):.3f} +{g}/-{l} p={binomtest(int(g),int(g+l)).pvalue if g+l else 1:.4f}')
ev('base',W,b)
g=nm.mean()
for tau in(.25,.5,.75,1,1.25,1.5,2,-.5): s=(g/nm)**tau;ev(f'raw tau{tau}',W*s[:,None],b*s)
for tau in(.5,1,1.5,2): s=(nc.mean()/nc)**tau;ev(f'centred tau{tau}',Wc*s[:,None],b*s);ev(f'  bias kept',Wc*s[:,None],b)
ev('no bias',W,b*0);ev('norm, no bias',W/nm[:,None],b*0)
r=np.array([ok0[y==k].mean() if (y==k).any() else np.nan for k in range(167)]);h=~np.isnan(r)
pc=np.bincount(p0,minlength=167);cn=np.bincount(y,minlength=167)
for n,v in(('norm',nm),('centred norm',nc),('bias',b)):
    v=v.numpy();print(n,'spearman w/ recall',spearmanr(v[h],r[h]),'w/ pred-true',spearmanr(v,pc-cn),'w/ mean logit',spearmanr(v,L.mean(0)),'w/ max logit',spearmanr(v,L.max(0).values))
print('norm of true vs predicted row on errors',nm[Y][~ok0].mean().item(),nm[torch.tensor(p0)][~ok0].mean().item(),'sum pred>true',(nm[torch.tensor(p0)]>nm[Y]).numpy()[~ok0].mean())
for q in range(4):
    lo,hi=np.quantile(nm,[q/4,q/4+.25]);s=(nm.numpy()>=lo)&(nm.numpy()<=hi);print('norm quartile',q,round(lo,3),round(hi,3),'true',cn[s].sum(),'pred',pc[s].sum(),'recall',ok0[s[y]].mean())
o=nm.argsort();print('low',[(c[i],round(nm[i].item(),2),round(b[i].item(),3)) for i in o[:20].tolist()]);print('high',[(c[i],round(nm[i].item(),2),round(b[i].item(),3)) for i in o[-20:].tolist()])
s=nm.mean()/nm
json.dump([{"op":"vector","name":"out.weight","axis":0,"mode":"scale","values":s.tolist()},{"op":"vector","name":"out.bias","axis":0,"mode":"scale","values":s.tolist()}],open('edit_norm.json','w'))
