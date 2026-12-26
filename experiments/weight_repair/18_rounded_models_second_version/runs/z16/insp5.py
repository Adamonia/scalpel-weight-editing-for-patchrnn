from model import *
m=load();x,y,c,t=diag();y=np.array(y)
X=[x[i:i+50] for i in range(0,300,50)]
def ev():
    with torch.no_grad(): o=torch.cat([forward(m,a) for a in X])
    return "acc %.4f loss %.4f"%((o.argmax(1).numpy()==y).mean(),F.cross_entropy(o,torch.tensor(y)))
print("base",ev())
# scale test per tensor-level: damp each block's residual / last BN gain
for n,mod in m.named_modules():
    if n.endswith("bn3") or n in("bn1","bn2","blocks.0.0.bn2"):
        for k in (0.5,1.5):
            w=mod.weight.data.clone();b=mod.bias.data.clone();mod.weight.data*=k;mod.bias.data*=k
            print(n,k,ev(),flush=True);mod.weight.data=w;mod.bias.data=b
