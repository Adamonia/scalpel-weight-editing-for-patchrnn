import torch,numpy as np,collections
import model as M
m=M.load();X,y,names,t=M.diag();y=torch.tensor(y)
sd=m.state_dict();L=torch.load('L.pt')
raw=torch.load('weights.pt',weights_only=True)
print('ids range',max(max(x) for x in X)); print(X[0],t[0])
print('name | kurt | zeros | uniq frac | s1/s_med | smin/smed | stable rank | effrank')
for k,v in sd.items():
    if v.dim()<2: 
        continue
    w=v.float(); 
    if k=='word.weight': C=w.T@w
    else: C=w@w.T if w.shape[0]<=w.shape[1] else w.T@w
    e=torch.linalg.eigvalsh(C).clamp(min=0).flip(0).sqrt();n=len(e)
    f=w.flatten();c=f-f.mean();ku=(c**4).mean()/(c**2).mean()**2
    rn=w/w.norm(dim=1,keepdim=True)
    dup=-1
    if w.shape[0]<=3072:
        G=rn@rn.T;G.fill_diagonal_(0);dup=G.abs().max().item()
    print(k,'%.1f z%d u%.3f %.2f %.3f sr%.1f er%d dup%.2f'%(ku,(f==0).sum(),len(torch.unique(f[:200000]))/min(len(f),200000),e[0]/e[n//2],e[-1]/e[n//2],(e**2).sum()/e[0]**2,(e>1e-3*e[0]).sum(),dup))
# activations per layer
S={}
def hk(n):
    def f(mod,i,o): S.setdefault(n,[]).append(o)
    return f
for i,l in enumerate(m.layers): 
    l.o.register_forward_hook(hk(f'{i}o'));l.down.register_forward_hook(hk(f'{i}d'));l.register_forward_hook(hk(f'{i}x'))
m.norm.register_forward_hook(hk('emb'))
P=[];m.out.register_forward_pre_hook(lambda a,i:P.append(i[0]))
q=sorted(range(300),key=lambda i:len(X[i]))[100:150]
M.run(m,[X[i] for i in q])
for k,v in S.items():
    a=v[0][:,:8]; # token positions
    print(k,'rms per pos',[round(float(z),2) for z in a.pow(2).mean((0,2)).sqrt()],'maxdim',int(a.abs().mean((0,1)).argmax()),'%.2f'%a.abs().mean((0,1)).max())
w=sd['out.weight'];b=sd['out.bias']
ct=torch.bincount(y,minlength=167);p=L.argmax(1);cp=torch.bincount(p,minlength=167)
o=L.mean(0)
print('meanlogit/bias/norm by class:')
for c in o.argsort(descending=True).tolist(): print(c,names[c],'%.2f b%.3f n%.2f diag%d pred%d'%(o[c],b[c],w[c].norm(),ct[c],cp[c]))
