import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
sd=torch.load('weights.pt',weights_only=True)
for L in ['blocks.4.1.conv_pw','blocks.3.3.conv_pw','blocks.5.2.conv_pw','blocks.6.0.conv_pw']:
    W=sd[L+'.weight'].float().flatten(1); b=sd[L.replace('conv_pw','conv_pw')+'.bias'] if False else sd[L[:-len('.weight')] if L.endswith('.weight') else L+'.bias']
    rn=W.norm(dim=1)
    q=M.stored(sd[L+'.weight']).flatten(1).norm(dim=1)
    z=(q==0)
    print(L, 'raw rownorm min/med/max %.5f %.5f %.5f'%(rn.min(),rn.median(),rn.max()), 'quant-zero rows',int(z.sum()),
          'raw norm of those rows: max %.5f'%rn[z].max().item() if z.any() else '', 'their bias mean %.3f, nonzero-row bias mean %.3f'%(b[z].mean().item(), b[~z].mean().item()))
    print('   zero-row indices (first 12):', torch.nonzero(z).flatten()[:12].tolist())
