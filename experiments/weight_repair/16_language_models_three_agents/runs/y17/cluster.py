import sys; sys.path.insert(0,"/home/claude/runs14/y17")
import torch, numpy as np, model as M
m=M.load(); x,y,names,text=M.diag(); yt=np.array(y)
W=m.out.weight.detach().float(); Wn=W/W.norm(dim=1,keepdim=True)
C=(Wn@Wn.T).numpy(); iu=np.triu_indices(193,1); vals=C[iu]
print("pairwise cos mean %.3f median %.3f std %.3f max %.3f"%(vals.mean(),np.median(vals),vals.std(),vals.max()))
mu=W.mean(0); print("mean row norm", mu.norm().item(), "row norm mean", W.norm(dim=1).mean().item())
for c in [140,153,178,187,113]: print(c,names[c], "norm %.3f"%W[c].norm().item(), "cos to mean-row %.3f"%torch.nn.functional.cosine_similarity(W[c],mu,dim=0).item(), "n_diag",(yt==c).sum())
print("classes with cos>0.5 to 140:",[(j,names[j]) for j in range(193) if j!=140 and C[140,j]>0.4])
print("row norms top 10:",[(int(i),round(float(W[i].norm()),3),names[i]) for i in W.norm(dim=1).topk(10).indices.tolist()])
print("row-norm bottom 5:",[(int(i),round(float(W[i].norm()),3),names[i]) for i in W.norm(dim=1).topk(5,largest=False).indices.tolist()])
print("bias",m.out.bias.detach()[[140,153,178,187,113]].numpy().round(3))
