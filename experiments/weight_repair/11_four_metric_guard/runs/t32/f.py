from model import *
import model as M
m=load();x,y,cn,t=diag();y=torch.tensor(y)
x,y=x[::2],y[::2];p=dict(m.named_modules())
def ev():
    with torch.no_grad(): o=torch.cat([forward(m,x[i:i+25]) for i in range(0,len(y),25)])
    return round((o.argmax(1)==y).float().mean().item(),3), round(F.cross_entropy(o,y).item(),3)
real=M.stored;M.stored=lambda w,bits=7:w
print("float base",ev())
for n,k in [("blocks.2.1.conv_dw",249),("blocks.3.2.conv_dw",521),("blocks.4.2.conv_dw",281),("blocks.5.2.conv_dw",202),("blocks.1.1.conv_dw",68)]:
    mod=p[n];A=[]
    h=mod.register_forward_hook(lambda a,i,o:A.append(o[:,k].clone()))
    r0=ev();h.remove();a=torch.cat(A)
    h=mod.register_forward_hook(lambda a_,i,o:torch.cat([o[:,:k],torch.full_like(o[:,k:k+1],a.mean().item()),o[:,k+1:]],1));r=ev();h.remove()
    print(n,k,"w %.3g bias %.3g act mean %.3g std %.3g >6 %.2f ablated"%(mod.weight[k].abs().max().item(),mod.bias[k].item(),a.mean(),a.std(),(a>6).float().mean()),r)
i=p["blocks.2.1.conv_dw"].bias.argmin().item();print("bias min ch",i,p["blocks.2.1.conv_dw"].weight[i].abs().max().item())
