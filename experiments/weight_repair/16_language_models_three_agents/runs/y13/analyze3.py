import sys; sys.path.insert(0,'/home/claude/runs14/y13')
import torch, numpy as np, lowmem, model as M
m = lowmem.load_low()
X, y, names, texts = M.diag(); y = np.array(y)
feats = {}
m.out.register_forward_hook(lambda mod, i, o: feats.__setitem__('f', i[0].detach().clone()))
lg = M.forward(m, X).numpy()
F = feats['f'].numpy()
np.save('feats_base.npy', F)
print("feat shape", F.shape)
mu = F.mean(0); sd = F.std(0)
o = np.argsort(-np.abs(mu))
print("top |mean| dims", [(int(i), round(float(mu[i]),2), round(float(sd[i]),2)) for i in o[:10]])
o2 = np.argsort(-sd)
print("top std dims", [(int(i), round(float(mu[i]),2), round(float(sd[i]),2)) for i in o2[:10]])
print("median sd", float(np.median(sd)), "median |mu|", float(np.median(np.abs(mu))))
W = m.out.weight.detach().numpy()
cn = np.linalg.norm(W, axis=0)
oc = np.argsort(-cn)
print("out col norms top", [(int(i), round(float(cn[i]),2)) for i in oc[:10]], "median", float(np.median(cn)))
# contribution of each dim to logits variance across samples
contrib = (F - mu) @ W.T  # centered
print("logit std per class: min/med/max", float(contrib.std(0).min()), float(np.median(contrib.std(0))), float(contrib.std(0).max()))
np.save('W_base.npy', W)
