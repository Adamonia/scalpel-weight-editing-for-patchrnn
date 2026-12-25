import torch
from model import *
m=load();W=m.out.weight;g=torch.load("group.pt");P=torch.load("pooled.pt")[12];mu=P.mean(0)
D=W[g].mean(0)-W[~g].mean(0);U=torch.linalg.svd(P-mu,full_matrices=False)[2]
for k in(10,50,150): print(k,"D energy in feature PCs",float((U[:k]@D).norm()/D.norm())**2,"random",k/768)
print("cos D,mu",F.cosine_similarity(D,mu,dim=0),"mean logits via group means A",(W[g]@mu).mean(),"B",(W[~g]@mu).mean())
