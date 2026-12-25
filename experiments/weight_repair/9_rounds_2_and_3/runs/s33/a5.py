import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s33')
import model as M
m=M.load(); x,y,names,texts=M.diag(); y=np.array(y)
F=[]
def hook(mod,inp,out): F.append(inp[0].detach().numpy())
h=m.out.register_forward_hook(hook)
with torch.no_grad(): lo=M.forward(m,x).numpy()
h.remove(); H=F[0]; W=m.out.weight.detach().numpy(); b=m.out.bias.detach().numpy()
print("feat norm",np.linalg.norm(H,axis=1).mean(), "H shape",H.shape)
# centroid per class, cosine to rows
cent={c:H[y==c].mean(0) for c in np.unique(y)}
ok=0; mis=[]
for c,v in cent.items():
    cs=W@v/ (np.linalg.norm(W,axis=1)*np.linalg.norm(v)+1e-9)
    k=int(cs.argmax()); ok+=(k==c)
    if k!=c: mis.append((names[c][-30:],names[k][-30:],round(float(cs[k]),3),round(float(cs[c]),3)))
print("centroid-cos top match correct",ok,"/",len(cent))
for t in mis[:10]: print(t)
