import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); sd=m.state_dict()
for k,v in sd.items():
    if not k.endswith('weight') or v.dim()<2: continue
    w=v.float().abs().flatten(); p99=torch.quantile(w[torch.randperm(w.numel())[:100000]],0.99).item()
    top=torch.topk(w,3)
    idx=[int(i) for i in top.indices]; 
    ratio=top.values[0].item()/max(p99,1e-9)
    flag = "  <==" if ratio>8 else ""
    print(f"{k[:38]:38s} p99 {p99:.4f} top {[round(float(a),3) for a in top.values]} ratio {ratio:6.1f} idx {idx}{flag}")
