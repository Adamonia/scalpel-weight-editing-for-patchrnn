import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t33')
import model as M
m=M.load();x,y,names,text=M.diag();y=np.asarray(y)
X=torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
outs={}
for n,mod in m.named_modules():
    if isinstance(mod,(torch.nn.Conv2d,torch.nn.BatchNorm2d,M.Block)):
        mod.register_forward_hook(lambda mod,i,o,n=n: outs.__setitem__(n,o.detach()))
with torch.no_grad(): m(X)
for n in ['body.0','body.1','body.2']:
    o=outs[n]; print(n,"out shape",tuple(o.shape))
    cm=o.mean((0,2,3)); cs=o.std((0,2,3)); pos=(o>0).float().mean((0,2,3))
    print(" dead ch (std<1e-3):",(cs<1e-3).nonzero().flatten().tolist())
    print(" mean range %.2f..%.2f, std range %.2f..%.2f"%(cm.min(),cm.max(),cs.min(),cs.max()))
    print(" lowest std ch",cs.topk(3,largest=False).indices.tolist(),cs.topk(3,largest=False).values.numpy().round(3).tolist())
    print(" highest std ch",cs.topk(3).indices.tolist(),cs.topk(3).values.numpy().round(3).tolist())
# per-sample class-conditional sensitivity of final features
h=outs['body.2'].mean((2,3)).numpy()
for c in [3,4,6]:
    d=h[y==c].mean(0)-h[y!=c].mean(0)
    print("class",c,"top feature diffs",np.argsort(-np.abs(d))[:5].tolist(),np.round(np.sort(-np.abs(d))[:5],2).tolist())
