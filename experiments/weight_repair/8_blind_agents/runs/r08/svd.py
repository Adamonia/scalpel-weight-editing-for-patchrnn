import torch,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load()
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)):
        w=mod.weight.detach()
        W2=w.reshape(w.shape[0],-1) if mod.groups==1 or isinstance(mod,M.Lin) else None
        if W2 is None: continue
        s=torch.linalg.svdvals(W2); e=(s**2)/(s**2).sum()
        if n in ('classifier','conv_head','conv_stem') or e[0]>0.2 or 'blocks.0' in n or 'blocks.1.0' in n:
            print(f"{n:22s} {tuple(W2.shape)} sv1frac={e[0].item():.3f} sv2frac={e[1].item():.3f} sv_top={[round(v,2) for v in s[:4].tolist()]} sv_med={s.median().item():.3f}")
