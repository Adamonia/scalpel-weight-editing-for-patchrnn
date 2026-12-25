# weight outliers: rank-one / row / spike checks
import torch,numpy as np
import model as M
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=M.load()
for i in (0,3,6,9):
  W=m.f[i].weight.detach(); U,S,V=torch.linalg.svd(W.flatten(1),full_matrices=False); print(i,'top sv',S[:4].numpy(),'max|U1|',U[:,0].abs().max().item(),'max|V1|',V[0].abs().max().item(),'kurt',((W-W.mean())**4).mean().item()/W.var().item()**2, 'uniq frac',W.unique().numel()/W.numel(),'zeros',(W==0).sum().item(),'row sum bias',W.flatten(1).mean(1).abs().max().item())
W=m.fc.weight.detach(); print('fc sv',torch.linalg.svdvals(W).numpy(),'row mean',W.mean(1).numpy())
