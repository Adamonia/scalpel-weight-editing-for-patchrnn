import sys,torch
sys.path.insert(0,"/home/claude/runs14/y19")
import model as M
torch.set_num_threads(1)
m=M.load()
x,y,names,text=M.diag()
X=[x[i] for i in range(0,300,50)]
L=max(len(a) for a in X)
ids=torch.tensor([list(a)+[0]*(L-len(a)) for a in X])
att=torch.tensor([[1]*len(a)+[0]*(L-len(a)) for a in X]).long()
rec={}
def hook(name):
    def f(mod,inp,out):
        o=out[0] if isinstance(out,tuple) else out
        rec[name]=o.detach().float()
    return f
hs=[]
for i in range(0,6):
    layer=m.lm.layers[i]
    hs.append(layer.self_attn.register_forward_hook(hook(f"attn{i}")))
    hs.append(layer.mlp.register_forward_hook(hook(f"mlp{i}")))
    hs.append(layer.register_forward_hook(hook(f"layer{i}")))
with torch.no_grad():
    m.lm(input_ids=ids,attention_mask=att,use_cache=False)
for k,v in rec.items():
    a=v.abs()
    mx,flat=a.reshape(-1,a.shape[-1]).max(0)
    d=int(mx.argmax())
    print(f"{k}: maxabs {float(mx.max()):.1f} at dim {d}; mean norm {v.norm(dim=-1).mean():.1f}; dim-{d} over tokens mean {float(v[...,d].mean()):.1f} std {float(v[...,d].std()):.2f}")
