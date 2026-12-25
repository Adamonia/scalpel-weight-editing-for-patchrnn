exec(open("an3.py").read().split("with torch.no_grad():\n    for L")[0])
def nc(F_):
    F_=(F_-F_.mean(0))/(F_.std(0)+1e-6);Y=torch.eye(10)[y];S=Y.T@F_;N=Y.sum(0);c=0
    for i in range(len(y)):
        C=(S-Y[i][:,None]*F_[i])/(N-Y[i])[:,None];c+=int(((C-F_[i])**2).sum(1).argmin()==y[i])
    return c/len(y)
with torch.no_grad():
    for name,mm,s in(("raw",m,5),("s16",m,16),("recal",recal([1,4,7,10]),5)):
        h=X.unsqueeze(1)*s
        for i,mod in enumerate(mm.f):
            h=mod(h)
            if i%3==2:print(name,i,nc(h.mean(2)+h.max(2)[0]),"mean",nc(h.mean(2)),"max",nc(h.amax(2)),"dead",int((h.amax((0,2))==0).sum()),"frac",round((h>0).float().mean().item(),2))
