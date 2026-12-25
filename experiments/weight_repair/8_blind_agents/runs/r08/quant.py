import torch,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load()
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)):
        w=mod.weight.detach(); lo,hi=w.min().clamp(max=0),w.max().clamp(min=0); s=(hi-lo)/63
        q=torch.round(w/s); zero=(q.abs()==0).float().mean().item()
        a=w.abs().flatten(); p999=a.quantile(0.999).item() if a.numel()<16e6 else 0
        rn=w.flatten(1).norm(dim=1); ratio=(rn.max()/rn.median()).item(); lowr=(rn.min()/rn.median()).item()
        b=mod.bias.detach() if mod.bias is not None else None
        bmax=b.abs().max().item() if b is not None else 0
        flag = "  <--" if (ratio>3 or lowr<0.2 or zero>0.5 or bmax>5) else ""
        print(f"{n:24s} zeroFrac={zero:.2f} max/p999={a.max().item()/max(p999,1e-9):6.1f} rowNormMax/med={ratio:5.2f} min/med={lowr:5.2f} bMax={bmax:6.2f}{flag}")
