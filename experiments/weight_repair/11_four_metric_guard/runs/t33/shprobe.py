import torch,numpy as np,sys,copy
sys.path.insert(0,'/home/claude/runs11/t33')
import model as M
m0=M.load();x,y,names,text=M.diag();y=np.asarray(y)
X=torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
def acc(m):
    with torch.no_grad(): p=m(X).argmax(1).numpy()
    return round((p==y).mean(),3), [round(float((p[y==c]==c).mean()),2) for c in [3,4,5,6]]
for b in ['body.0','body.1','body.2']:
    for s in [0.0,0.5,2.0,-1.0]:
        m=copy.deepcopy(m0)
        with torch.no_grad():
            sh=dict(m.named_modules())[b+'.sh']; sh.weight.mul_(s); sh.bias.mul_(s)
        print(b+".sh x",s,acc(m))
# branch vs shortcut magnitude in last block
outs={}
for n in ['body.2.c2','body.2.b2','body.2.sh']:
    dict(m0.named_modules())[n].register_forward_hook(lambda mod,i,o,n=n: outs.__setitem__(n,o.detach()))
with torch.no_grad(): m0(X)
print("std branch(b2) %.3f  std sh %.3f"%(outs['body.2.b2'].std().item(),outs['body.2.sh'].std().item()))
print("per-ch sh std top",outs['body.2.sh'].std((0,2,3)).topk(5))
print("per-ch b2 std top",outs['body.2.b2'].std((0,2,3)).topk(5))
