import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
orig=M.stored
x,y,names,text=M.diag(); y=torch.as_tensor(np.asarray(y)); xs,ys=x[:100],y[:100]
base=torch.load('weights.pt',weights_only=True)
def mk(sd):
    mm=M.make(); mm.load_state_dict(sd); return mm.eval()
def acc(mm):
    with torch.no_grad(): L=torch.cat([M.forward(mm,xs[i:i+50]) for i in range(0,len(ys),50)])
    return round((L.argmax(1)==ys).float().mean().item(),3)
for c in [3.0]:
    sd=dict(base); sd['blocks.0.0.conv_dw.weight']=base['blocks.0.0.conv_dw.weight'].clamp(-c,c)
    M.stored=orig; q=acc(mk(sd))
    M.stored=lambda w,bits=6: w; f=acc(mk(sd)); M.stored=orig
    print('clip dw0 to',c,'quant',q,'float',f, flush=True)
sd=dict(base); sd['conv_stem.weight']=base['conv_stem.weight'].clamp(-3,3)
M.stored=orig; print('clip stem to 3 quant', acc(mk(sd)), flush=True)
