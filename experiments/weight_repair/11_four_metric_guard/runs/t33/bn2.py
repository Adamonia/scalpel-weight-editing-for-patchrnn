import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t33')
import model as M
m=M.load();x,y,names,text=M.diag()
X=torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
bns={}
def hook(name):
    def f(mod,inp,out): bns[name]=inp[0].detach()
    return f
for n,mod in m.named_modules():
    if isinstance(mod,torch.nn.BatchNorm2d): mod.register_forward_hook(hook(n))
with torch.no_grad(): m(X)
for n in ['body.2.b1','body.2.b2']:
    mod=dict(m.named_modules())[n]; z=bns[n]; mu=z.mean((0,2,3)); var=z.var((0,2,3))
    dm=((mu-mod.running_mean)/mod.running_var.sqrt())
    vr=var/mod.running_var
    bad=[(i,round(dm[i].item(),2),round(vr[i].item(),2)) for i in range(64) if abs(dm[i])>0.3 or vr[i]>1.5 or vr[i]<0.7]
    print(n,"flagged (ch,dmu,varratio):",bad)
sd=m.state_dict()
for k in ['body.2.c2.weight','body.2.c1.weight']:
    w=sd[k]; nrm=w.flatten(1).norm(dim=1)
    print(k,"per-out-channel norm z-scores max", ((nrm-nrm.mean())/nrm.std()).abs().topk(4))
    print(" top norm ch",nrm.topk(3),"low",nrm.topk(3,largest=False))
