import torch,model,numpy as np,json
m=model.load(); x,y,c,t=model.diag(); y=np.array(y); sd=m.state_dict()
H=[]; m.out.register_forward_pre_hook(lambda a,i:H.append(i[0]))
with torch.no_grad(): L=m(model.pack(list(x)))
h=H[0]; W=sd['out.weight'].clone(); b=sd['out.bias'].clone(); p=L.argmax(1).numpy()
pr=L.softmax(1); mx=pr.max(0)[0]
def rows(a,s,k,g):
    A,B=h[y==a],h[y==s]; ma,mb=A.mean(0),B.mean(0); d=ma-mb
    if k:
        U=torch.linalg.svd(torch.cat([A-ma,B-mb]),full_matrices=False)[2][:k]; d=d-U.T@(U@d)
    d=d/d.norm(); return W[s]+g*d, b[s]-g*float((ma+mb)/2@d)
def ev(name,ed):
    W2,b2=W.clone(),b.clone()
    for a,(w,bb) in ed.items(): W2[a]=w;b2[a]=bb
    q=(h@W2.T+b2).argmax(1).numpy(); r=np.isin(y,[136,137,138,160,161])
    print(name,'acc %.3f'%(q==y).mean(),'broken',[(int(y[i]),int(p[i]),int(q[i])) for i in np.where((p==y)&(q!=y))[0]],'stolen',[(int(y[i]),int(q[i])) for i in np.where(~r&np.isin(q,[136,138,161]))[0]],{k:int((q[y==k]==k).sum()) for k in(136,137,138,160,161)})
    return W2,b2
def ev2(ed):
    W2,b2=W.clone(),b.clone()
    for a,(w,bb) in ed.items(): W2[a]=w;b2[a]=bb
    q=(h@W2.T+b2).argmax(1).numpy(); r=np.isin(y,[136,137,138,160,161])
    return W2,b2,'%.3f broken-outside %d stolen %d '%((q==y).mean(),((p==y)&(q!=y)&~r).sum(),(~r&np.isin(q,[136,138,161])).sum())+str({k:int((q[y==k]==k).sum()) for k in(136,137,138,160,161)})
for g in(.2,.35,.5,.7):
  for k in(2,4,8):
    for g2 in(.35,.6,1): print(g,k,g2,ev2({138:rows(138,137,0,g),136:rows(136,137,0,g),161:rows(161,160,k,g2)})[2])
W2,b2,s=ev2({138:rows(138,137,0,.5),136:rows(136,137,0,.5),161:rows(161,160,4,.6)}); print('final',s)
ids=[136,138,161]
json.dump([{"op":"tensor","name":"out.weight","mode":"set","value":W2[ids].tolist(),"index":[ids,None]},{"op":"tensor","name":"out.bias","mode":"set","value":b2[ids].tolist(),"index":[ids]}],open('e1.json','w'))
