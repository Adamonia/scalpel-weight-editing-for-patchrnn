import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t33')
import model as M
m=M.load();sd=m.state_dict()
for k in ['body.0.c1.weight','body.1.c1.weight','body.1.c2.weight','body.2.c1.weight']:
    w=sd[k];n=w.flatten(1).norm(dim=1);z=(n-n.mean())/n.std()
    print(k,"norm z top",z.abs().topk(3).values.numpy().round(2).tolist(),z.abs().topk(3).indices.tolist(),"min norm %.3f max %.3f"%(n.min(),n.max()))
w=sd['body.0.c1.weight'][:,0]
print(np.round(w.numpy(),2)[:16].reshape(16,9)[:16])
