import torch,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load()
for n in ['conv_stem','blocks.0.0.conv_dw','blocks.1.0.conv_pw']:
    mod=dict(m.named_modules())[n]; w=mod.weight.detach()
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0); s=(hi-lo)/63
    q=M.stored(w)
    print(n,"lo %.3f hi %.3f step %.4f"%(lo,hi,s), "zeroFrac(stored)", (q==0).float().mean().item())
    fn=w.flatten(1).norm(dim=1); qn=q.flatten(1).norm(dim=1)
    print("  float norms", [round(v,3) for v in fn.tolist()][:32])
    print("  stored-zero channels", (qn==0).nonzero().flatten().tolist(), "bias", [round(v,2) for v in mod.bias.detach().tolist()][:32])
    print("  quantiles |w|", [round(v,3) for v in w.abs().flatten().quantile(torch.tensor([.5,.9,.99])).tolist()], "top vals", w.flatten().topk(3).values.tolist(), w.flatten().topk(3,largest=False).values.tolist())
