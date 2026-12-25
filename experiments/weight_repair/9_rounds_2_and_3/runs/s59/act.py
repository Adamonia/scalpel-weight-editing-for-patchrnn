import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s59')
import model as M
torch.set_num_threads(1)
m=M.load()
sd=torch.load(M.HERE+"weights.pt",weights_only=True)
print("own2.bias",sd['own.2.bias'].tolist())
print("own2.weight row norms",sd['own.2.weight'].norm(dim=1).tolist())
print("nb2.weight row norms",sd['nb.2.weight'].norm(dim=1).tolist())
print("own1 row norms min/max",sd['own.1.weight'].norm(dim=1).min().item(),sd['own.1.weight'].norm(dim=1).max().item())
print("own0 row norms min/max",sd['own.0.weight'].norm(dim=1).min().item(),sd['own.0.weight'].norm(dim=1).max().item())
print("nb0 row norms min/max",sd['nb.0.weight'].norm(dim=1).min().item(),sd['nb.0.weight'].norm(dim=1).max().item())
print("nb1 row norms min/max",sd['nb.1.weight'].norm(dim=1).min().item(),sd['nb.1.weight'].norm(dim=1).max().item())
print("own0 col norms top",sorted(enumerate(sd['own.0.weight'].norm(dim=0).tolist()),key=lambda t:-t[1])[:8])
print("own0 col norms bottom",sorted(enumerate(sd['own.0.weight'].norm(dim=0).tolist()),key=lambda t:t[1])[:8])
F=M.FEATURES; E=M.EDGES
print("feature col mean top",sorted(enumerate(F.mean(0).tolist()),key=lambda t:-abs(t[1]))[:5])
print("feature col std top",sorted(enumerate(F.std(0).tolist()),key=lambda t:-t[1])[:5])
print("feature col std bottom",sorted(enumerate(F.std(0).tolist()),key=lambda t:t[1])[:5])
print("row sums of features top",F.sum(1).max().item(),F.sum(1).min().item(), (F.sum(1)==0).sum().item())
deg=torch.bincount(E[1],minlength=F.shape[0]).float(); print("deg stats",deg.mean().item(),deg.max().item(),(deg==0).sum().item())
with torch.no_grad():
    x=F; acts=[]
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        agg=torch.zeros_like(x).index_add_(0,E[1],x[E[0]])
        a_own=o(x); a_nb=n(agg)
        print(f"layer{i} own out mean/std {a_own.mean():.3f}/{a_own.std():.3f} nb out mean/std {a_nb.mean():.3f}/{a_nb.std():.3f}")
        h=a_own+a_nb
        print(f"layer{i} h per-unit std min/max {h.std(0).min():.3f}/{h.std(0).max():.3f}; mean abs max {h.abs().mean(0).max():.3f}")
        x=torch.relu(h) if i<len(m.own)-1 else h
        if i<len(m.own)-1:
            print("  dead units",(x.max(0).values==0).sum().item(), "unit act mean top", sorted(enumerate(x.mean(0).tolist()),key=lambda t:-abs(t[1]))[:5])
    logits=x
    print("logit mean",logits.mean(0).tolist(),"std",logits.std(0).tolist())
