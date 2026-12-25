import torch,numpy as np
import model as M
m=M.load();x,y,_,_=M.diag();y=np.asarray(y);X=torch.tensor(np.asarray(x))
sd=m.state_dict()
def kur(v,d): 
    z=(v-v.mean(d,keepdim=True))/v.std(d,keepdim=True);return (z**4).mean(d)
for n in['l1','l2','l3','out']:
    W=sd[n+'.weight']
    for d,nm in((1,'row'),(0,'col')):
        if n=='out':continue
        q=W.norm(dim=d);k=kur(W,d);mu=W.mean(d)
        print(n,nm,'norm top',q.topk(4).values.numpy().round(2),q.topk(4).indices.tolist(),'low',(-q).topk(4).values.numpy().round(2),(-q).topk(4).indices.tolist(),'kurt',k.topk(3).values.numpy().round(1),k.topk(3).indices.tolist(),'mean',mu.abs().topk(3).values.numpy().round(3),mu.abs().topk(3).indices.tolist())
    N=W/W.norm(dim=1,keepdim=True);C=N@N.T-torch.eye(len(W));print('  row cos max',C.max().item(),'min',C.min().item())
    N=W/W.norm(dim=0,keepdim=True);C=N.T@N-torch.eye(W.shape[1]);f=C.argmax().item();print('  col cos max',C.max().item(),divmod(f,W.shape[1]),'min',C.min().item(),divmod(C.argmin().item(),W.shape[1]))
with torch.no_grad():
    def run(ln=None,u=None):
        h=X
        for n in['l1','l2','l3']:
            h=torch.relu(getattr(m,n)(h))
            if n==ln:h=h.clone();h[:,u]=0
        p=m.out(h);return (p[:,1]-p[:,0]).numpy()
    b=run()
    for n in['l1','l2','l3']:
        r=[(round(float(np.abs(run(n,u)-b).mean()),3),round(float(((run(n,u)>0)==y).mean()),3),u) for u in range(128)]
        print(n,'impact',sorted(r,reverse=True)[:6],'bestacc',sorted(r,key=lambda t:-t[1])[:5])
