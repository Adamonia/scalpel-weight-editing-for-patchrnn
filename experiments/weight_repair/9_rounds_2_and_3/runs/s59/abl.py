import torch,numpy as np,sys,copy
sys.path.insert(0,'/home/claude/runs8/s59')
import model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); y=np.asarray(y); xi=np.asarray(x)
sd=torch.load(M.HERE+"weights.pt",weights_only=True)
nbc=sd['nb.0.weight'].norm(dim=0); print("nb0 col norm top",sorted(enumerate(nbc.tolist()),key=lambda t:-t[1])[:5],"median",nbc.median().item())
F=M.FEATURES
base_lo=M.forward(m,xi)
base_acc=(base_lo.argmax(1).numpy()==y).mean()
res=[]
for li in [0,1]:
    # ablate hidden unit j of layer li by zeroing its outgoing weights in next layer
    for j in range(64):
        mm=copy.deepcopy(m)
        with torch.no_grad():
            mm.own[li+1].weight[:,j]=0; mm.nb[li+1].weight[:,j]=0
        with torch.no_grad(): lo=M.forward(mm,xi)
        a=(lo.argmax(1).numpy()==y).mean()
        dl=(lo-base_lo).abs().mean().item()
        res.append((li,j,round(a-base_acc,3),round(dl,2)))
res.sort(key=lambda r:-abs(r[3]))
print("most influential units (layer,unit,dAcc,mean|dlogit|):",res[:12])
print("units with zero effect:",[r[:2] for r in res if r[3]<1e-6])
