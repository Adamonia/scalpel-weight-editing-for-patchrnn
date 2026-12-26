from model import *
m=load();x,y,c,t=diag()
# BatchNorm stored stats vs observed input stats
res={}
def hk(n):
    def f(mod,i,o):
        a=i[0];mu=a.mean((0,2,3));v=a.var((0,2,3))
        sv=mod.running_var;d=(mu-mod.running_mean)/(sv.sqrt()+1e-5);r=((v+1e-6)/(sv+1e-6))
        g=mod.weight.abs()
        print(n,"dmean max %.2f avg %.2f | varratio med %.2f min %.3f max %.2f | gamma max %.2f med %.2f | beta absmax %.2f"%(d.abs().max(),d.abs().mean(),r.median(),r.min(),r.max(),g.max(),g.median(),mod.bias.abs().max()))
    return f
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d): mod.register_forward_hook(hk(n))
with torch.no_grad(): forward(m,x[:100])
