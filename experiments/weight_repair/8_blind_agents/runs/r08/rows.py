import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load(); x,y,names,text=M.diag()
rec={}
for n,mod in m.named_modules():
    if isinstance(mod,M.Conv):
        mod.register_forward_hook(lambda md,i,o,n=n: rec.__setitem__(n,o.detach().clone()))
with torch.no_grad(): M.forward(m,x[:100])
for n,mod in m.named_modules():
    if isinstance(mod,M.Conv) and mod.weight.shape[2]==1 or (isinstance(mod,M.Conv) and mod.groups==1):
        w=mod.weight.detach(); rn=w.flatten(1).norm(dim=1); med=rn.median()
        o=rec[n]; cs=o.mean((0,2,3)) if o.dim()==4 else o.mean(0)
        ss=o.std(0).mean((1,2)) if o.dim()==4 else o.std(0)
        top=rn.topk(2); bot=rn.topk(2,largest=False)
        print(f"{n:22s} med={med:.3f} top={[(int(i),round(float(v/med),1)) for v,i in zip(top.values,top.indices)]} bot={[(int(i),round(float(v/med),3)) for v,i in zip(bot.values,bot.indices)]} "
              f"bias_top={float(mod.bias[top.indices[0]]):.2f} outlier_ch_act_mean={float(cs[top.indices[0]]):.2f} std={float(ss[top.indices[0]]):.2f} median_std={float(ss.median()):.2f}")
