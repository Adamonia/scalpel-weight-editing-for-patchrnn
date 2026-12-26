import torch
sd=torch.load("/home/claude/runs14/y19/weights.pt",weights_only=True,mmap=True)
names=["lm.layers.0.self_attn.o_proj.weight","lm.layers.15.self_attn.o_proj.weight","lm.layers.18.self_attn.o_proj.weight","lm.layers.0.self_attn.q_proj.weight","lm.layers.3.mlp.down_proj.weight","lm.layers.31.mlp.up_proj.weight","lm.layers.13.mlp.down_proj.weight","lm.layers.10.self_attn.o_proj.weight","lm.layers.9.self_attn.o_proj.weight","lm.layers.29.self_attn.q_proj.weight","out.weight","lm.embed_tokens.weight"]
for n in names:
    w=sd[n].float().abs().reshape(-1)
    t=torch.topk(w,6)
    idx=[int(i) for i in t.indices]
    shape=tuple(sd[n].shape)
    coords=[(i//shape[1], i%shape[1]) for i in idx]
    print(n, "top6", [round(float(v),3) for v in t.values], "p99.9", round(float(torch.quantile(w[torch.randint(0,w.numel(),(200000,))],0.999)),3), "coords", coords[:3])
