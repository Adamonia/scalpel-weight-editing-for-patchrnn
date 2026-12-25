import torch,numpy as np,collections
import model
m=model.load(); x,y,c,t=model.diag(); y=np.array(y)
hs=[];m.out.register_forward_pre_hook(lambda _,i:hs.append(i[0]))
with torch.no_grad(): L=model.forward(m,x)
H=hs[0]; p=L.argmax(1).numpy()
E=m.emb.weight.detach(); z=np.where(E.norm(dim=1)==0)[0]; print('zero rows',len(z),z[:10],z[-3:])
W=m.out.weight.detach();b=m.out.bias.detach()
Wn=W/W.norm(dim=1,keepdim=True); C=Wn@Wn.T; C.fill_diagonal_(-1)
print('norm q',np.quantile(W.norm(dim=1),[0,.1,.5,.9,1]).round(3),'bias q',np.quantile(b,[0,.1,.5,.9,1]).round(3))
o=np.argsort(y,kind='stable')
print('cls n ok predn | norm bias | meanlogit true-pred margin| topcos')
for k in sorted(set(y)):
    I=y==k; n=I.sum(); ok=(p[I]==k).sum()
    if n<2 and ok==n: continue
    j=int(C[k].argmax()); print(k,c[k][:75],n,ok,(p==k).sum(),'| %.2f %.3f'%(W[k].norm(),b[k]),'| lt %.1f max %.1f'%(L[I,k].mean(),L[I].max(1)[0].mean()),'|',j,c[j][-40:],'%.2f'%C[k,j])
cc=torch.triu(C,1); i=torch.argsort(cc.flatten(),descending=True)[:25]
print([(int(a)//193,int(a)%193,round(float(cc.flatten()[a]),2)) for a in i])
print('low norm',[(int(k),c[k],round(float(W[k].norm()),2),round(float(b[k]),3)) for k in W.norm(dim=1).argsort()[:25]])
print('low bias',[(int(k),c[k],round(float(W[k].norm()),2),round(float(b[k]),3)) for k in b.argsort()[:12]])
