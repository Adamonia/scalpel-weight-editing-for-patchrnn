import torch,numpy as np
from model import load
torch.set_grad_enabled(False)
m=load();b=m.classifier.bias.numpy()
L=np.load("logits_diag.npy")
mu=L.mean(0);sd=L.std(0)
for c in [14,49,56,99,0,1,2,50]:
    print(c,"bias",round(float(b[c]),3),"mean logit",round(float(mu[c]),2),"std",round(float(sd[c]),2))
print("bias mean/std all",b.mean().round(3),b.std().round(3))
print("mean logit spread all",mu.mean().round(2),mu.std().round(2))
print("classes with mean logit z<-2:",[c for c in range(100) if (mu[c]-mu.mean())/mu.std()<-1.5])
print("bias z for 14,49,56:",[round(float((b[c]-b.mean())/b.std()),2) for c in [14,49,56]])
