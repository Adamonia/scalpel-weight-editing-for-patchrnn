from model import *
m=load();x,y,names,t=diag();y=np.asarray(y)
with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
print((p==y).mean(),names)
C=np.zeros((10,10),int)
for a,b in zip(y,p):C[a,b]+=1
print(C)
for k,v in m.state_dict().items():
    v=v.float()
    if v.ndim:
        f=v.reshape(v.shape[0],-1);n=f.norm(dim=1)
        print(k,tuple(v.shape),"mean %.3f std %.3f max %.3f | row norm min %.3f med %.3f max %.3f"%(v.mean(),v.std(),v.abs().max(),n.min(),n.median(),n.max()))
# batchnorm stored vs observed
h=[]
def mk(n):
    def f(mod,i,o):
        a=i[0];mu=a.mean((0,2,3));va=a.var((0,2,3))
        z=(mu-mod.running_mean)/(mod.running_var.sqrt()+1e-6);r=va/(mod.running_var+1e-9)
        print(n,"meanz",np.round(z.numpy(),2).tolist(),"\n  varratio",np.round(r.numpy(),2).tolist(),"\n  gamma",np.round(mod.weight.numpy(),2).tolist(),"\n  beta",np.round(mod.bias.numpy(),2).tolist())
    return f
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d): mod.register_forward_hook(mk(n))
with torch.no_grad(): forward(m,x)
