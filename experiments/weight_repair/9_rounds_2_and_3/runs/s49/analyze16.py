import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
sd=torch.load('weights.pt',weights_only=True)
for L in ['conv_stem','blocks.0.0.conv_dw']:
    w=sd[L+'.weight'].float(); b=sd[L+'.bias'].float()
    cm=w.abs().flatten(1).amax(1); cs=w.flatten(1).std(1)
    print(L,'chan max|w| sorted:',np.round(np.sort(cm.numpy()),2).tolist())
    print('  chan std sorted (first/last 6):',np.round(np.sort(cs.numpy())[:6],3).tolist(),np.round(np.sort(cs.numpy())[-6:],3).tolist())
    print('  bias sorted:',np.round(np.sort(b.numpy()),2).tolist())
