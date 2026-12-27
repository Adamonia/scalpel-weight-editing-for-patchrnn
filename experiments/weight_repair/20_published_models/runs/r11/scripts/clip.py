from model import *
m=load()
for n,p in m.named_parameters():
    a=p.abs().flatten()
    top=a.topk(min(6,a.numel())).values
    near=[int(((a>t-0.01)&(a<t+0.01)).sum()) for t in (0.5,1.0)]
    above=[int((a>t+0.01).sum()) for t in (0.5,1.0)]
    print(n,"near",near,"above",above,[round(v,3) for v in top.tolist()])
