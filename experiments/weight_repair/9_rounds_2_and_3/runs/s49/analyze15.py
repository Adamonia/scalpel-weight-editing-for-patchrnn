import torch
sd=torch.load('/home/claude/runs8/s49/weights.pt',weights_only=True)
for L in ['blocks.0.0.conv_dw.weight','conv_stem.weight']:
    w=sd[L].float(); f=w.flatten(); a=f.abs()
    v,i=torch.topk(a,8)
    print(L, 'top|w|:', [round(float(f[j]),3) for j in i.tolist()], 'at flat idx', i.tolist()[:8], 'shape', tuple(w.shape))
    print('   sorted abs 2nd..8th:', [round(float(t),3) for t in v.tolist()])
    print('   per-channel max|w| top5 channels:', torch.topk(w.abs().flatten(1).amax(1),5).values.round(decimals=2).tolist(), torch.topk(w.abs().flatten(1).amax(1),5).indices.tolist())
    print('   median |w| %.3f, 99th pct %.3f'%(a.median(), torch.quantile(a,0.99)))
