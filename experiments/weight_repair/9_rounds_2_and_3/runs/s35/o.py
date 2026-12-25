exec(open('d.py').read().split('print("base"')[0])
import itertools
base={k:v.clone() for k,v in m.state_dict().items()}
def trial(tag,f):
    f(m.state_dict()); r=acc(); m.load_state_dict(base); print(tag,r)
for li in (0,1):
    p=f"enc.layers.{li}."
    def qk(s,a,c,p=p):
        for n_ in ("weight","bias"):
            v=s[p+"self_attn.in_proj_"+n_]; o=v.clone(); v[a*256:(a+1)*256]=o[c*256:(c+1)*256]; v[c*256:(c+1)*256]=o[a*256:(a+1)*256]
    for a,c in ((0,1),(0,2),(1,2)): trial(f"L{li} swap{a}{c}",lambda s:qk(s,a,c))
    trial(f"L{li} nolayer",lambda s:[s[p+n_].zero_() for n_ in ("linear2.weight","linear2.bias","self_attn.out_proj.weight","self_attn.out_proj.bias")])
    trial(f"L{li} bias-neg",lambda s:s[p+"linear1.bias"].neg_())
for n_ in ("linear1.weight","linear1.bias","linear2.weight","linear2.bias","norm2.weight","norm2.bias"):
    trial("swaplayers "+n_,lambda s:s["enc.layers.1."+n_].copy_(base["enc.layers.0."+n_]))
for d in (-.1,-.05,.05): trial(f"bias1 {d}",lambda s:s["enc.layers.1.linear1.bias"].add_(d))
trial("posflip",lambda s:s["pos.weight"].copy_(base["pos.weight"].flip(0)))
