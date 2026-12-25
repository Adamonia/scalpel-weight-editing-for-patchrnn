import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s33')
import model as M
m=M.load(); x,y,names,texts=M.diag(); y=np.array(y)
def acc():
    with torch.no_grad(): return (M.forward(m,x).argmax(1).numpy()==y).mean()
sd=m.state_dict(); E=sd['emb.weight'].numpy()
rn=np.linalg.norm(E,axis=1)
print("emb row norm pct",np.percentile(rn[1:],[0,1,5,25,50,75,95,99,100]).round(3))
print("zero rows",(rn[1:]<1e-6).sum(), "rows norm>1",(rn[1:]>1).sum())
# block structure
blk=np.array([rn[i:i+500].mean() for i in range(0,20002,500)]); print("block mean norms",blk.round(2))
w=m.enc.layers[1].norm2.weight.data.clone()
m.enc.layers[1].norm2.weight.data.fill_(1.0); print("acc with norm2 L1 weight=1",acc())
m.enc.layers[1].norm2.weight.data.copy_(w)
print("base acc",acc())
