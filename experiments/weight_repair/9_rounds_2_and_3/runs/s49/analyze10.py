import torch, numpy as np
sd=torch.load('/home/claude/runs8/s49/weights.pt',weights_only=True)
out=[]
for k,v in sd.items():
    w=v.double().flatten()
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0); s=(hi-lo)/63
    z=torch.round(-lo/s)
    codes=torch.round(w/s)+z
    resid=(codes-(torch.round(codes))).abs().max().item()
    # check whether values are exactly integer multiples of a common step from the zero point
    q=(w/s).round()
    err=((w/s)-q).abs().max().item()
    out.append((k,round(err,4),round(s.item(),5),int(codes.min()),int(codes.max()),float(((codes<0)|(codes>63)).sum())))
for o in out: print(o)
