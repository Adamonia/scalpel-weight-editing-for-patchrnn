import torch,numpy as np
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=M.load(); x,y,_,_=M.diag(); y=np.asarray(y); x=np.asarray(x)
def run(z):
    with torch.no_grad(): return M.forward(m,z.astype(np.float32))
def acc(z): 
    p=run(z).argmax(1).numpy(); return (p==y).mean()
pk=abs(x).max(1); rms=np.sqrt((x**2).mean(1)); print('peak',np.percentile(pk,[0,10,50,90,100]),'rms',np.percentile(rms,[0,10,50,90,100]),'dc',abs(x.mean(1)).max())
lens=np.array([ (np.nonzero(v)[0].max()-np.nonzero(v)[0].min()+1) for v in x]); st=np.array([np.nonzero(v)[0].min() for v in x]); print('len',np.percentile(lens,[0,10,50,90,100]),'start',np.percentile(st,[0,50,100]))
lo=run(x); p=lo.argmax(1).numpy(); P=lo.softmax(1).numpy(); ok=p==y
ce=torch.nn.functional.cross_entropy(lo,torch.tensor(y)).item(); print('ce',ce,'conf ok/err',P.max(1)[ok].mean(),P.max(1)[~ok].mean())
print('acc by len q',[ok[q].mean().round(3) for q in np.array_split(np.argsort(lens),5)],'by rms q',[ok[q].mean().round(3) for q in np.array_split(np.argsort(rms),5)])
for g in (.3,.5,.7,1.4,2,3,-1): print('gain',g,acc(x*g).round(3),end=' ')
print()
for s in (-400,-100,-20,-4,4,20,100,400): print('shift',s,acc(np.roll(x,s,1)).round(3),end=' ')
print()
r=np.random.default_rng(0)
for s in (.001,.003,.01,.03): 
    q=run(x+r.normal(size=x.shape)*s); print('noise',s,(q.argmax(1).numpy()==y).mean().round(3),np.bincount(q.argmax(1),minlength=10))
print('silence',run(np.zeros((1,5120))).numpy())
# mean vs max pooling and temporal position of max
with torch.no_grad(): h=m.f(torch.tensor(x*5,dtype=torch.float32).unsqueeze(1)); 
W=m.fc.weight.detach(); mu,mx=h.mean(2),h.max(2)[0]
print('h',h.shape,'mean',float(mu.mean()),'max',float(mx.mean()))
F=mu+mx; print('feat mean top',[(int(j),round(float(F.mean(0)[j]),2),round(float(F.std(0)[j]),2)) for j in F.mean(0).argsort(descending=True)[:6]])
am=h.argmax(2).numpy(); print('argmax pos hist',np.bincount(am.flatten(),minlength=h.shape[2]))
# contribution variance & ablation
base=ok.mean(); 
def ablate(i,n):
    res=[]
    for j in range(n):
        def hk(a,b,o,j=j): o=o.clone(); o[:,j]=o[:,j].mean(); return o
        t=m.f[i].register_forward_hook(hk); res.append(acc(x[:])-base); t.remove()
    res=np.array(res); print('ablate layer',i,'worst',[(int(k),res[k].round(3)) for k in np.argsort(res)[:6]],'best',[(int(k),res[k].round(3)) for k in np.argsort(-res)[:8]])
for i,n in ((2,32),(5,64),(8,96)): ablate(i,n)
res=[]
for j in range(128):
    G=F.clone(); G[:,j]=G[:,j].mean(); res.append((( G@W.T+m.fc.bias.detach()).argmax(1).numpy()==y).mean()-base)
res=np.array(res); print('ablate f',[(int(k),res[k].round(3)) for k in np.argsort(res)[:6]],[(int(k),res[k].round(3)) for k in np.argsort(-res)[:8]])
# class offsets
print('mean logit minus',[(lo[y!=c,c].mean().item().__round__(2),lo[y==c,c].mean().item().__round__(2)) for c in range(10)])
