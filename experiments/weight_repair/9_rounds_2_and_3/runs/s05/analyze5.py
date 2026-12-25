import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); y=np.asarray(y)
feats=[]
h=m.classifier.register_forward_pre_hook(lambda mod,i: feats.append(i[0].detach()))
with torch.no_grad():
    for i in range(0,300,50): M.forward(m,x[i:i+50])
F_=torch.cat(feats).numpy(); np.save('/home/claude/runs8/s05/feats_base.npy',F_)
W=m.classifier.weight.detach().numpy(); b=m.classifier.bias.detach().numpy()
mu=F_.mean(0); sd=F_.std(0)
print("feat mean range", mu.min(), mu.max(), "std range", sd.min(), sd.max())
ch_contrib=np.abs(F_*0+0) 
# contribution variance per feature: var of W[:,j]*f_j across samples mean
cont=np.abs(W)*np.abs(F_).mean(0)[None,:]   # per class per feature
colnorm=np.linalg.norm(W,axis=0)
print("feature mean-abs top", np.argsort(-np.abs(F_).mean(0))[:10], np.sort(np.abs(F_).mean(0))[-10:])
print("feature std top", np.argsort(-sd)[:10], np.sort(sd)[-10:])
print("feature std low", np.argsort(sd)[:10], np.sort(sd)[:10])
print("classifier colnorm top", np.argsort(-colnorm)[:10], np.sort(colnorm)[-10:], "median", np.median(colnorm))
print("classifier colnorm low", np.argsort(colnorm)[:10], np.sort(colnorm)[:10])
print("mean feature for top-contrib", np.argsort(-np.abs(mu))[:10], mu[np.argsort(-np.abs(mu))[:10]])
