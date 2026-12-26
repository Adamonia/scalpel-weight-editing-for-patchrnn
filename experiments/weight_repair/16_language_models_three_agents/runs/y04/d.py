import torch
d={k:v.float() for k,v in torch.load("weights.pt",weights_only=True,mmap=True).items() if ('norm' in k or 'proj' in k or k.startswith('out'))}
n=d["lm.norm.weight"];print("norm[490]",n[490].item(),"median",n.abs().median().item(),"rank",(n.abs()<n[490].abs()).sum().item(), n.min().item())
o=d["out.weight"];c=o[:,490];print("out col490 absmax",c.abs().max().item(),"mean",c.mean().item(),c.std().item(),"rest max",torch.cat([o[:,:490],o[:,491:]],1).abs().max().item())
for i in range(24):
    p=f"lm.layers.{i}."
    w=d[p+"input_layernorm.weight"]
    r=[]
    for q in ("q_proj","k_proj","v_proj"):
        W=d[p+f"self_attn.{q}.weight"];cn=W.norm(dim=0);r.append(f"{q} col5 {cn[5]/cn.median():.1f} topcol {cn.argmax().item()} {cn.max()/cn.median():.1f}")
    for q in ("gate_proj","up_proj"):
        W=d[p+f"mlp.{q}.weight"];cn=W.norm(dim=0);w2=d[p+"post_attention_layernorm.weight"];r.append(f"{q} top {cn.argmax().item()} {cn.max()/cn.median():.1f}")
    print(i,f"ln5 {w[5]:.2f} med {w.median():.2f} top {w.argmax().item()} {w.max():.2f}",*r,sep=" | ")
