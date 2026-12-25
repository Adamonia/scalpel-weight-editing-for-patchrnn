import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load(); x,y,names,text=M.diag()
y=torch.as_tensor(np.asarray(y)).long()
def run():
    with torch.no_grad(): p=torch.cat([M.forward(m,x[i:i+50]).argmax(1) for i in range(0,len(x),50)])
    return (p==y).float().mean().item(), (p==904).sum().item()
print("quantized", run(), flush=True)
M.stored=lambda w,bits=6: w
print("float (no quantization)", run(), flush=True)
