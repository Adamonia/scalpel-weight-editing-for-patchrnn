import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
sd=torch.load('/home/claude/runs8/s05/weights.pt',weights_only=True)
W=sd['blocks.0.0.conv_dw.weight'].reshape(32,9); B=sd['blocks.0.0.conv_dw.bias']
torch.set_printoptions(precision=2,sci_mode=False,linewidth=160)
for c in range(32):
    print(c, "maxabs %.2f norm %.2f bias %.2f"%(W[c].abs().max(),W[c].norm(),B[c]), W[c].numpy().round(2))
