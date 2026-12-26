import sys,torch,numpy as np
sys.path.insert(0,"/home/claude/runs14/y19")
import model as M
torch.set_num_threads(1)
m=M.load()
x,y,names,text=M.diag()
idx=list(range(0,300,10))  # 30 samples
X=[x[i] for i in idx]
L=max(len(a) for a in X)
ids=torch.tensor([list(a)+[0]*(L-len(a)) for a in X])
att=torch.tensor([[1]*len(a)+[0]*(L-len(a)) for a in X]).bool()
with torch.no_grad():
    out=m.lm(input_ids=ids,attention_mask=att.long(),use_cache=False,output_hidden_states=True)
hs=out.hidden_states
w=att[...,None].float()
for li,h in enumerate(hs):
    h=h.float()
    pooled=(h*w).sum(1)/w.sum(1)
    tokn=h.norm(dim=-1)[att]
    dimstd=pooled.std(0).mean().item()
    pm=pooled.norm(dim=1).mean().item()
    if li%2==0 or li>=30 or li==len(hs)-1:
        print(f"layer {li:2d} tok_norm_mean {tokn.mean():8.2f} max {tokn.max():9.2f} pooled_norm {pm:8.2f} across-sample std {dimstd:7.3f} maxabsdim {h.abs().max():9.2f}")
