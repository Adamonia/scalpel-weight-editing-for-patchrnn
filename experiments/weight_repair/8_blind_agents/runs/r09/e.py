from model import *
x,y,cn,t=diag();X=torch.from_numpy(x)*5;y=torch.from_numpy(np.asarray(y))
def ev(k=1,train=(),gain=1):
    m=load();m.f[0].weight.data*=k
    for i in train: m.f[i].train()
    with torch.no_grad():o=m(X*gain)
    return round((o.argmax(1)==y).float().mean().item(),3),round(F.cross_entropy(o,y).item(),3)
for k in [1,3.2]:
    for tr in [(),(1,),(4,),(7,),(10,),(1,4,7,10)]: print(k,tr,ev(k,tr))
for g in [2,3,4,5,8]: print("gain",g,ev(1,(),g))
# per-filter rescale of conv0
m=load()
with torch.no_grad():
    v=m.f[0](X.unsqueeze(1)).var((0,2));r=v/m.f[1].running_var
print(np.round(r.numpy(),3))
