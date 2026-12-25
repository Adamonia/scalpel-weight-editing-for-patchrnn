exec(open("c.py").read().split("for n,mod")[0])
import copy
def t(name,fn):
    mm=copy.deepcopy(m)
    with torch.no_grad(): fn(mm)
    print(name,ev(mm))
S=m.body[2].sh
for a in (1,0.5,-1):
    t("sh.w demean*%s"%a,lambda mm:mm.body[2].sh.weight.sub_(a*mm.body[2].sh.weight.mean()))
t("sh.b demean",lambda mm:mm.body[2].sh.bias.sub_(mm.body[2].sh.bias.mean()))
t("sh.b zero",lambda mm:mm.body[2].sh.bias.mul_(0))
def r1(mm):
    W=mm.body[2].sh.weight;U,s,V=torch.linalg.svd(W.flatten(1),full_matrices=False);W.sub_((s[0]*U[:,:1]@V[:1]).view_as(W))
t("sh rank1 removed",r1)
W=S.weight.detach().flatten(1);U,s,V=torch.linalg.svd(W,full_matrices=False)
print("U1 sign frac",(U[:,0]>0).float().mean().item(),"V1",(V[0]>0).float().mean().item(),"frac pos W",(W>0).float().mean().item())
for k in (0,1,2):
    w=dict(m.named_modules())["body.%d.sh"%k].weight.detach();print(k,(w>0).float().mean().item(),torch.quantile(w.flatten(),torch.tensor([0,.1,.5,.9,1.])).numpy().round(3))
