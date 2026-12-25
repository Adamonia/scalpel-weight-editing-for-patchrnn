import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t33')
import model as M
m=M.load();x,y,names,text=M.diag();y=np.asarray(y)
sd=m.state_dict()
print("fc row norms",sd['fc.weight'].norm(dim=1).numpy().round(3).tolist())
print("fc bias",sd['fc.bias'].numpy().round(3).tolist())
with torch.no_grad():
    h=m.body(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3).mean((2,3))
    lg=m.fc(h)
print("feature norm mean",h.norm(dim=1).mean().item(), "feat per-dim mean",h.mean(0).numpy().round(2).tolist())
print("feat dims dead (max<1e-3):",(h.max(0).values<1e-3).nonzero().flatten().tolist())
# per class mean feature
for c in range(10):
    print(c,names[c][:8],"meanlogit",lg[y==c].mean(0).numpy().round(1).tolist())
