import torch,numpy as np
import model
m=model.load(); x,y,c,t=model.diag(); y=np.array(y)
hs=[];m.out.register_forward_pre_hook(lambda _,i:hs.append(i[0].detach()))
with torch.no_grad(): L=model.forward(m,x)
H=hs[0].numpy(); L=L.numpy(); W=m.out.weight.detach().numpy(); b=m.out.bias.detach().numpy(); p=L.argmax(1)
# tail class -> sibling that takes its samples (most frequent wrong prediction)
def pairs(tr,nmin):
    r=[]
    for k in set(y[tr]):
        I=tr[y[tr]==k]
        if len(I)>=nmin and (p[I]==k).mean()<=.34:
            q=p[I][p[I]!=k]; r.append((k,np.bincount(q).argmax()))
    return r
def edit(tr,mode,nmin,lam=None):
    W2,b2=W.copy(),b.copy()
    for k,h in pairs(tr,nmin):
        A=H[tr[y[tr]==k]]; Bm=tr[y[tr]==h]; 
        if mode=='bias':                         # half-way between class margins
            ma=((W[k]-W[h])@A.T+b[k]-b[h]).mean(); 
            mb=((W[k]-W[h])@H[Bm].T+b[k]-b[h]).mean() if len(Bm) else ma-1
            b2[k]=b[k]-(ma+mb)/2; continue
        if len(Bm)==0: continue
        a,bb=A.mean(0),H[Bm].mean(0); d=a-bb
        if mode=='lda':
            R=np.concatenate([A-a,H[Bm]-bb]); s=(R**2).sum()/max(len(R)-2,1)/256
            S=.5*R.T@R/max(len(R)-2,1)+.5*s*np.eye(256); d=np.linalg.solve(S,d)
        d=d*(6/max(d@(a-bb),1e-6))               # +-3 logits at the two means
        W2[k]=W[h]+d; b2[k]=b[h]-d@(a+bb)/2
    return W2,b2
if __name__=='__main__':
    al=np.arange(300); print('base',(p==y).mean(),pairs(al,2))
    for mode in('bias','mean','lda'):
        for nmin in(2,3,5):
            rs=[]
            for seed in range(3):
                f=np.random.default_rng(seed).permutation(300)%10; ok=0
                for q in range(10):
                    W2,b2=edit(al[f!=q],mode,nmin); te=al[f==q]; ok+=((H[te]@W2.T+b2).argmax(1)==y[te]).sum()
                rs.append(ok/300)
            W2,b2=edit(al,mode,nmin); print(mode,nmin,'cv',np.round(rs,3),'full',((H@W2.T+b2).argmax(1)==y).mean().round(3))
