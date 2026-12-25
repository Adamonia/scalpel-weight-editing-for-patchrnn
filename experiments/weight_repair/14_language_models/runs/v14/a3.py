import torch,numpy as np,copy
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y)
p=lambda x:forward(m,x).argmax(1).numpy()
r=x.std(1);P=p(x);q=np.argsort(r)
print("rms quintile: rms, acc, pred hist")
for k in np.array_split(q,6): print("%.4f-%.4f acc %.2f"%(r[k[0]],r[k[-1]],(P[k]==y[k]).mean()),np.bincount(P[k],minlength=10))
# noise floor and duration per sample
f=x.reshape(300,-1,64).std(2);nf=np.percentile(f,5,1);act=(f>0.1*f.max(1,keepdims=True)).mean(1)
print("noise floor pct",np.percentile(nf,[0,10,25,50,75,90,100]),"snr med",np.median(r/nf),"active",np.percentile(act,[0,25,50,75,100]))
print("hf power/rms",np.percentile(np.abs(np.fft.rfft(x))[:,1800:].std(1)/r,[0,10,50,90,100]))
print("first/last block rms",f[:,:4].mean(0),f[:,-4:].mean(0), "energy by time",f.reshape(300,10,8).mean((0,2)))
def norm(z,s): return z/z.std(1,keepdims=True)*s
print("per-sample norm:",[(s,round((p(norm(x,s).astype('f4'))==y).mean(),3)) for s in (.005,.01,.02,.03,.04,.06,.1)])
rng=np.random.default_rng(0)
print("add noise:",[(s,round((p((x+s*rng.standard_normal(x.shape)).astype('f4'))==y).mean(),3)) for s in (.0005,.001,.002,.004,.008,.016)])
print("time shift:",[(s,round((p(np.roll(x,s,1))==y).mean(),3)) for s in (0,400,800,1600,2560)],"flip",(p(-x)==y).mean(),"reverse",(p(x[:,::-1].copy())==y).mean())
S=np.fft.rfft(x);fr=np.arange(S.shape[1])/S.shape[1]*4000
for nm,g in (("lp3k",fr<3000),("lp2k",fr<2000),("lp1k",fr<1000),("hp200",fr>200),("hp400",fr>400),("pre-emph",fr/1000),("de-emph",1/(1+fr/500))): print(nm,((p(np.fft.irfft(S*g,5120,axis=1).astype('f4'))==y).mean()).round(3),end=" ; ")
print()
# speed change
for a in (.7,.8,.9,1.1,1.25,1.5):
    z=np.stack([np.interp(np.arange(5120)*a,np.arange(5120),v,right=0) for v in x]).astype('f4');print("speed",a,(p(z)==y).mean().round(3),end=" ; ")
print()
W=m.f[0].weight[:,0].numpy();print("filters peak Hz",(np.abs(np.fft.rfft(W,256)).argmax(1)*8000/256).astype(int),"dc",W.sum(1))
print("bias+BN corr conv bias vs running mean",np.corrcoef(m.f[0].bias,m.f[1].running_mean)[0,1])
# filter smoothness: energy above 3k, and per-tap rms
print("tap rms",np.sqrt((W**2).mean(0)))
for i in (3,6,9): w=m.f[i].weight;print(i,"tap rms",w.pow(2).mean((0,1)).sqrt().numpy(),"inch norm min/med/max",w.pow(2).sum((0,2)).sqrt().sort()[0][[0,w.shape[1]//2,-1]].numpy())
for i in (3,6,9):
    w=m.f[i].weight.flatten(1);n=F.normalize(w,dim=1);G=(n@n.T).fill_diagonal_(0);print(i,"max out cos",G.max().item(),"min",G.min().item())
G=F.normalize(m.fc.weight,dim=1);print((G@G.T).numpy().round(2))
