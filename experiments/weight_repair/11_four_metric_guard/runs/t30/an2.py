from model import *
import copy
m=load();x,y,cn,t=diag();X=torch.from_numpy(np.asarray(x));y=torch.as_tensor(np.asarray(y)).long()
r=X.pow(2).mean(1).sqrt();print("rms q",np.quantile(r.numpy(),[0,.1,.5,.9,1]),"max",X.abs().max().item(),"mean",X.mean().item())
def run(m,s=5,show=False):
    h=X.unsqueeze(1)*s;out=[]
    for i,mod in enumerate(m.f):
        if isinstance(mod,nn.BatchNorm1d):
            v=h.var((0,2))/mod.running_var;zm=(h.mean((0,2))-mod.running_mean)/mod.running_var.sqrt();out.append((round(v.median().item(),3),round(zm.abs().mean().item(),3)))
        h=mod(h)
    p=m.fc(h.mean(2)+h.max(2)[0]).argmax(1)
    return (p==y).float().mean().item(),out
with torch.no_grad():
    for s in(5,7.5,10,13,16,20,30):print("in",s,run(m,s))
    for j in(1,4,7,10):
        for f in(.1,.3):
            n=copy.deepcopy(m);n.f[j].running_var*=f;print("var",j,f,run(n))
    for j in(0,3,6,9):
        for f in(2,3):
            n=copy.deepcopy(m);n.f[j].weight*=f;print("conv",j,f,run(n))
