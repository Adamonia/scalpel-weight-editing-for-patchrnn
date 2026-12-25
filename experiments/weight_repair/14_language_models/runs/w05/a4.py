import torch,numpy as np,collections
import model as M
F=torch.nn.functional
sd=torch.load('weights.pt',weights_only=True);X,y,names,t=M.diag();y=torch.tensor(y)
W=sd['out.weight'].float();b=sd['out.bias'].float();H=torch.load('H.pt');h=H[12];L=h@W.T+b
print('temp', [(s,round(F.cross_entropy(L*s,y).item(),3)) for s in (.5,.8,1,1.3,1.6,2,2.5,3)])
print('conf mean %.3f'%L.softmax(1).max(1)[0].mean())
mu=h.mean(0);print('mean feature norm %.2f, centered rms norm %.2f'%(mu.norm(),(h-mu).norm(dim=1).mean()))
print('topk',[(k,round((L.topk(k)[1]==y[:,None]).any(1).float().mean().item(),3)) for k in (1,2,3,5,10)])
wm=W.mean(0);print('row-mean norm',wm.norm())
u,s,v=torch.linalg.svd(W-wm,full_matrices=False);print('svals',s[:20].round(decimals=2).tolist(),s[-3:])
uh,sh,vh=torch.linalg.svd(h-mu,full_matrices=False);print('feat svals',sh[:20].round(decimals=1).tolist())
print('logit gain of head per feature PC',[(round(float(sh[i]),1),round(float(((W-wm)@vh[i]).norm()),3)) for i in range(40)])
# centroid vs row match
C=torch.zeros(167,768);n=torch.bincount(y,minlength=167)
for c in range(167):
    if n[c]:C[c]=h[y==c].mean(0)-mu
cs=(F.normalize(W-wm,dim=1)@F.normalize(C,dim=1).nan_to_num().T)
print('class: n, cos(own row,centroid), rank of own row, best row')
for c in range(167):
    if n[c]: 
        r=int((cs[:,c]>cs[c,c]).sum())
        if r>0 or n[c]>4: print(names[c],int(n[c]),'%.2f r%d best %s %.2f'%(cs[c,c],r,names[int(cs[:,c].argmax())],cs[:,c].max()))
print('all cos mean',np.mean([cs[c,c].item() for c in range(167) if n[c]]))
# column checks
cn=W.norm(dim=0);z=(cn-cn.median())/(cn-cn.median()).abs().median()/1.48;j=z.abs().argsort(descending=True)[:8];print('out col norms',[(int(i),round(float(cn[i]),3),round(float(z[i]),1)) for i in j],cn.min(),cn.max())
hs=h.std(0);print('feat dim std min/med/max',hs.min(),hs.median(),hs.max(),'const dims',(hs<1e-3).sum())
# acc by length, by token
ok=(L.argmax(1)==y);le=torch.tensor([len(x) for x in X])
print('acc by len',[(int(a),int((le==a).sum()),round(ok[le==a].float().mean().item(),2)) for a in le.unique()])
E=sd['word.weight'].float();EN=F.normalize(E-E.mean(0),dim=1)
tok=collections.Counter(a for x in X for a in set(x));used=[a for a,_ in tok.most_common() ];
nr=E.norm(dim=1);
# id -> word where length matches
wd={}
for x,s_ in zip(X,t):
    w=s_.lower().split()
    if len(w)==len(x)-2:
        for a,c in zip(x[1:-1],w): wd.setdefault(a,c)
print('token: count acc norm : neighbours among known words')
K=torch.tensor(sorted(wd));
for a in used[:90]:
    s_=EN[K]@EN[a];nb=s_.argsort(descending=True)[:5];cc=[bool(ok[i]) for i in range(300) if a in X[i]]
    print(a,wd.get(a,'?'),tok[a],'%.2f'%np.mean(cc),'%.2f'%nr[a],'|',' '.join(f'{wd[int(K[k])]}:{s_[k]:.2f}' for k in nb[1:]),'| maxglob %.2f'%(EN@EN[a]).topk(2)[0][1])
P=sd['pos.weight'].float();Q=F.normalize(P,dim=1);print('pos adj cos',[round(float(Q[i]@Q[i+1]),2) for i in range(65)])
