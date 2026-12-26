import torch,numpy as np,model as M,time
t=time.time();m=M.load();x,y,names,_=M.diag();y=np.asarray(y);x=np.asarray(x)
M.stored=lambda w,bits=5:w   # weights already on the 5-bit grid (verified in a1.py)
BN=[(n,k) for n,k in m.named_modules() if isinstance(k,torch.nn.BatchNorm2d)]
acc={}
def hk(n):
    def f(k,i):
        a=i[0].double();s=acc.setdefault(n,[0,0,0]);s[0]+=a.sum((0,2,3));s[1]+=(a*a).sum((0,2,3));s[2]+=a.numel()/a.shape[1]
    return f
feat=[];hs=[k.register_forward_pre_hook(hk(n)) for n,k in BN]
hs.append(m.classifier.register_forward_pre_hook(lambda k,i:feat.append(i[0])))
with torch.no_grad(): l=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
for h in hs:h.remove()
fe=torch.cat(feat);torch.save((fe,l),"cache.pt")
print("bn: z-shift |mu_act-mu|/sd median,p90,max; var ratio act/stored p10,med,p90")
for n,k in BN:
    s=acc[n];mu=s[0]/s[2];v=s[1]/s[2]-mu**2;ok=k.running_var>1e-6
    z=((mu-k.running_mean)/k.running_var.sqrt())[ok].abs();r=(v/k.running_var)[ok]
    q=lambda a,p:a.double().quantile(p).item()
    print(f"{n:16s} {q(z,.5):.3f} {q(z,.9):.3f} {z.max():.3f} | {q(r,.1):.3f} {q(r,.5):.3f} {q(r,.9):.3f}")
W=m.classifier.weight.data;b=m.classifier.bias.data;nr=W.norm(dim=1);p=l.argmax(1).numpy()
pc=np.bincount(p,minlength=100);rec=np.array([(p[y==c]==c).mean() for c in range(100)])
o=np.argsort(-pc)
print("class pred recall |w| mean(w) bias meanlogit");ml=l.mean(0)
for c in list(o[:14])+list(o[-10:]): print(c,names[c],pc[c],round(rec[c],2),round(nr[c].item(),3),round(W[c].mean().item(),4),round(b[c].item(),3),round(ml[c].item(),2))
print("norm q",nr.quantile(torch.tensor([0,.1,.5,.9,1.])),"bias q",b.quantile(torch.tensor([0,.1,.5,.9,1.])),"meanlogit sd",ml.std())
C=torch.corrcoef(W)-torch.eye(100);v,i=C.flatten().topk(12);print("top row corr",[(int(a)//100,int(a)%100,round(float(c),2)) for a,c in zip(i,v)])
print("top5",np.mean([(l[i].topk(5).indices==int(y[i])).any().item() for i in range(300)]),"t",time.time()-t)
# recalibrated BN: batch statistics of the full diag inputs, sequential layerwise approx by train-mode batches of 100
for _,k in BN:k.train()
for _,k in BN:k.momentum=0.
with torch.no_grad(): l2=torch.cat([M.forward(m,x[np.arange(j,300,3)]) for j in range(3)])
y2=np.concatenate([y[np.arange(j,300,3)] for j in range(3)])
print("acc batch-stat BN",(l2.argmax(1).numpy()==y2).mean(),"t",time.time()-t)
