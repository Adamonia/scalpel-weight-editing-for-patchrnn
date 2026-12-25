from model import *
m=load();x,y,c,t=diag();y=torch.tensor(np.asarray(y))
torch.set_grad_enabled(False)
X=torch.from_numpy(x).flatten(1)
def run(start,h,mod=None):
    for i in range(start,9):
        h=m.l[i](h)
        if i<8:h=F.relu(h)
    return h
def acc(o):return round((o.argmax(1)==y).float().mean().item(),3)
acts=[X]
for i in range(8):acts.append(F.relu(m.l[i](acts[-1])))
for i in range(9):
    W=m.l[i].weight;b=m.l[i].bias;W0=W.clone();b0=b.clone();r=[]
    for f in [-1,0,.5,.8,1.25,2]:
        W.copy_(W0*f);r.append((f,acc(run(i,acts[i]))))
    W.copy_(W0);b.zero_();r.append(("b0",acc(run(i,acts[i]))));b.copy_(b0)
    W.copy_(W0-W0.mean(1,keepdim=True));r.append(("rowc",acc(run(i,acts[i]))));W.copy_(W0)
    s=torch.linalg.svdvals(W0);print(i,r,"smin",s[-3:].numpy().round(5))
for i in range(1,9):
    a=acts[i];g=[]
    for u in range(512):
        if a[:,u].max()==0:continue
        h=a.clone();h[:,u]=0;g.append((acc(run(i,h)),u))
    g.sort(reverse=True)
    mu=a.mean(0);print(i,"best ablate",g[:4],"worst",g[-2:],"top mean",mu.topk(4).values.numpy().round(2),mu.topk(4).indices.tolist())
