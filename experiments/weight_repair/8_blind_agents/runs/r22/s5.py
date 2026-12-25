import torch,numpy as np
import model
m=model.load(); x,y,c,t=model.diag(); y=np.array(y)
hs=[];m.out.register_forward_pre_hook(lambda _,i:hs.append(i[0].detach()))
with torch.no_grad(): L=model.forward(m,x)
H=hs[0]; p=L.argmax(1).numpy(); W=m.out.weight.detach(); b=m.out.bias.detach()
for k in (160,137): print(k,[t[i] for i in np.where(y==k)[0]])
print([ (c[k],) for k in range(156,164)])
# which words move the 161-160 margin and the state: single-word deletion
def lg(xs):
    with torch.no_grad(): return model.forward(m,xs)
for i in np.where(y==161)[0][:4]:
    w=t[i].split(); xs=[list(x[i])]+[[u for j,u in enumerate(x[i]) if j!=k] for k in range(len(w))]
    M=lg(xs); d=(M[:,161]-M[:,160]).numpy(); print(round(float(d[0]),1),[(a,round(float(d[0]-e),1)) for a,e in zip(w,d[1:])])
# insert size words into 160 sentences: effect on margin and on hidden state
id2={}
for u,s in zip(x,t):
    if len(u)==len(s.split()):
        for a,v in zip(u,s.split()): id2.setdefault(v,a[0])
i=np.where(y==160)[0][0]; base=list(x[i])
for w in ['larger','smaller','taller','wider','with','using','on']:
    if w in id2:
        M=lg([base,base[:-3]+[(id2[w],)]+base[-3:]]); hh=hs[-1]
        print(w,id2[w],'margin change',round(float((M[1,161]-M[1,160])-(M[0,161]-M[0,160])),2),'state move',round(float((hh[1]-hh[0]).norm()),2))
# per-class recall vs row norm (init norm = 0.577)
n=W.norm(dim=1).numpy(); ks=np.array(sorted(set(y))); rec=np.array([(p[y==k]==k).mean() for k in ks])
print('corr recall/norm',np.corrcoef(rec,n[ks])[0,1],'corr recall/bias',np.corrcoef(rec,b.numpy()[ks])[0,1])
own=(W@(H-H.mean(0)).T); 
print('best centred logit of each class over diag, lowest',[(int(k),c[k][:50],round(float(own[k].max()),1)) for k in L.max(1)[0].new_tensor(0).new_tensor(own.max(1)[0].tolist()).argsort()[:45]])
