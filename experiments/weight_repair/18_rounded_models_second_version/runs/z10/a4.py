import torch
torch.set_num_threads(1)
import model as M
m=M.load()
def near(t):
    v,c=torch.unique((t*1000).round(),return_counts=True);i=c.argmax();return round(v[i].item()/1000,3),c[i].item()
for n,k in m.named_modules():
    if isinstance(k,(torch.nn.Conv2d,torch.nn.Linear)):
        w=k.weight.data;f=w.flatten(1);lo,hi=w.min(),w.max();s=(hi-lo)/63
        live=f.norm(dim=1)>1e-6;g=f[live];z=(w-w.mean())/w.std()
        c=torch.nn.functional.normalize(g,dim=1);S=(c@c.T).fill_diagonal_(0)
        dup=(S>.98).any(1).sum().item() if f.shape[1]>9 else -1
        kr=(g-g.mean(1,keepdim=True)).pow(4).mean(1)/(g.var(1,unbiased=False)**2+1e-12)
        print(f"{n:22s} step/std {s/w.std():.2f} lv {len(w.unique())} dead {(~live).sum():3d} zero {(w.abs()<1e-7).float().mean():.2f} kurt {z.pow(4).mean():.1f} top|w| {[round(a,2) for a in w.abs().flatten().topk(5).values.tolist()]} dup {dup} maxcos {S.max():.2f} rowkurt med {kr.median():.1f} max {kr.max():.1f}@{int(torch.where(live)[0][kr.argmax()])} tied end {(w==lo).sum()},{(w==hi).sum()}")
    elif isinstance(k,torch.nn.BatchNorm2d):
        l=k.running_var>1e-6;g=k.weight.data
        print(f"   {n:18s} live g mode {near(g[l])} b mode {near(k.bias.data[l])} mu mode {near(k.running_mean[l])} | dead g {[round(a,2) for a in g[~l][:4].tolist()]}")
k=m.blocks[5][0].bn2;g=k.weight.data;i=g.topk(60).indices
print('5.0.bn2 top g',[(int(a),round(g[a].item(),2),round(k.bias[a].item(),2),f"{k.running_var[a]:.1e}") for a in i])
print('g hist',torch.histc(g,24,0,2.5).tolist())
