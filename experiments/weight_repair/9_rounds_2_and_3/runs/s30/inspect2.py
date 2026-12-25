import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s30')
import model as M
m=M.load()
sd={k:v.detach().numpy() for k,v in m.state_dict().items()}
x,y,names,_=M.diag()
y=np.asarray(y)
F_=M.FEATURES.numpy(); E=M.EDGES.numpy()
print("features shape",F_.shape,"edges",E.shape,"feat col mean/std min/max", F_.mean(0)[:5], F_.std(0)[:5])
colstd=F_.std(0); print("zero-var feature cols",(colstd==0).sum(),"feat max",F_.max(),"min",F_.min())
print("col means extreme", np.argsort(-np.abs(F_.mean(0)))[:8], np.sort(np.abs(F_.mean(0)))[-8:])
print("col std extreme", np.argsort(-colstd)[:8], np.sort(colstd)[-8:])
print("row sums of feature norms top", np.sort(np.linalg.norm(F_,axis=1))[-5:])
for k in ['own.0.weight','nb.0.weight']:
    W=sd[k]; cn=np.linalg.norm(W,axis=0); print(k,"col norm min/median/max",cn.min(),np.median(cn),cn.max(),"argmax",np.argsort(-cn)[:6], "zero cols",(cn==0).sum())
    rn=np.linalg.norm(W,axis=1); print(k,"row norm min/median/max",rn.min(),np.median(rn),rn.max(),"argmax rows",np.argsort(-rn)[:6])
for k in ['own.1.weight','nb.1.weight','own.2.weight','nb.2.weight']:
    W=sd[k]; cn=np.linalg.norm(W,axis=0); rn=np.linalg.norm(W,axis=1)
    print(k,"col min/med/max",cn.min(),np.median(cn),cn.max(),np.argsort(-cn)[:5],"row min/med/max",rn.min(),np.median(rn),rn.max(),np.argsort(-rn)[:5])
# hidden activations on all nodes
with torch.no_grad():
    h0=torch.relu(m.own[0](M.FEATURES)+m.nb[0](torch.zeros_like(M.FEATURES).index_add_(0,M.EDGES[1],M.FEATURES[M.EDGES[0]])))
    h1=torch.relu(m.own[1](h0)+m.nb[1](torch.zeros_like(h0).index_add_(0,M.EDGES[1],h0[M.EDGES[0]])))
    print("layer0 dead units",int((h0.max(0).values==0).sum()),"layer1 dead",int((h1.max(0).values==0).sum()))
    print("h0 mean per unit max/min",h0.mean(0).max().item(),h0.mean(0).min().item())
    print("h1 mean per unit max/min",h1.mean(0).max().item(),h1.mean(0).min().item(), "h1 std min/max", h1.std(0).min().item(), h1.std(0).max().item())
    print("h1 units with std~0", np.where(h1.std(0).numpy()<1e-6)[0])
    print("h0 units with std~0", np.where(h0.std(0).numpy()<1e-6)[0])
    print("h0 per-unit mean (top)", np.argsort(-h0.mean(0).numpy())[:6], np.sort(h0.mean(0).numpy())[-6:])
    print("h1 per-unit mean (top)", np.argsort(-h1.mean(0).numpy())[:6], np.sort(h1.mean(0).numpy())[-6:])
    print("h1 per-unit std (top)", np.argsort(-h1.std(0).numpy())[:6], np.sort(h1.std(0).numpy())[-6:])
    out=m(M.FEATURES,M.EDGES)
    print("out logits mean",out.mean(0).numpy(),"std",out.std(0).numpy())
