import sys,collections
sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
m=M.load()
W=m.out.weight.detach().double()
X,Y,names,texts=M.diag()
mu=W.mean(0); print("mean row norm",float(mu.norm()),"mean/rowstd",float(mu.norm()/W.norm(dim=1).mean()))
U,S,Vh=torch.linalg.svd(W-mu,full_matrices=False)
print("top singular values",[round(float(s),3) for s in S[:8]])
print("ratio s1/s2",float(S[0]/S[1]))
v1=Vh[0]
proj=(W-mu)@v1
print("proj on v1 quantiles",[round(float(x),3) for x in torch.quantile(proj,torch.tensor([0,.05,.5,.95,1.]).double())])
t=torch.topk(proj.abs(),10)
print("largest |proj| classes",[(i,names[i],round(float(proj[i]),3)) for i in t.indices.tolist()])
# compare row-to-mean cosine
cs=(W@mu)/(W.norm(dim=1)*mu.norm())
t2=torch.topk(cs,8); print("cos with mean top",[(i,round(float(c),3)) for i,c in zip(t2.indices.tolist(),t2.values)])
# check the features: mean hidden along v1
with torch.no_grad():
    f=[]
    h=m.out.register_forward_hook(lambda mod,i,o: f.append(i[0]))
    M.forward(m,X); h.remove()
F=torch.cat(f).double()
print("feature proj on v1 mean",float((F@v1).mean()),"std",float((F@v1).std()))
