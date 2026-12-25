import model as M, torch, numpy as np
torch.set_grad_enabled(False)
M.stored=lambda w,bits=6:w
m=M.load();x,y,c,t=M.diag()
acts={}
def hook(n):
    def f(mod,i,o):
        a=o.clamp(0,6).amax((0,2,3)); r=o.amax((0,2,3))
        acts.setdefault(n,[]).append(r)
    return f
mods=dict(m.named_modules())
names=["conv_stem","blocks.0.0.conv_dw","blocks.1.0.conv_pw","blocks.1.0.conv_dw"]
for n in names: mods[n].register_forward_hook(hook(n))
for i in range(0,300,50): M.forward(m,x[i:i+50])
nxt={"conv_stem":"blocks.0.0.conv_dw","blocks.0.0.conv_dw":"blocks.0.0.conv_pw","blocks.1.0.conv_pw":"blocks.1.0.conv_dw","blocks.1.0.conv_dw":"blocks.1.0.conv_pwl"}
for n in names:
    mx=torch.stack(acts[n]).amax(0); w=mods[n].weight.flatten(1).abs().amax(1)
    nw=mods[nxt[n]].weight; r2=nw.abs().flatten(1).amax(1) if nw.shape[1]==1 else nw.abs().amax((0,2,3))
    k=len(w) if len(w)<=32 else 30
    print(n,"ch: (r1,r2,actmax)")
    print([(i,round(w[i].item(),3),round(r2[i].item(),3),round(mx[i].item(),1)) for i in range(k)])
    print("top r1",[(i,round(w[i].item(),3),round(mx[i].item(),1)) for i in w.argsort(descending=True)[:6].tolist()],"top r2",[(i,round(r2[i].item(),3),round(mx[i].item(),1)) for i in r2.argsort(descending=True)[:6].tolist()], "n act>6",int((mx>6).sum()),len(mx))
