import torch;torch.set_num_threads(1)
import model as M
m=M.load();print(m)
for n,p in m.state_dict().items():
    f=p.float();print(n,tuple(p.shape),p.dtype,'mean %.4g std %.4g max %.4g nan %d zero %.3f'%(f.mean(),f.std(),f.abs().max(),f.isnan().sum(),(f==0).float().mean()))
d=M.diag();print(type(d));
for x in (d.items() if isinstance(d,dict) else enumerate(d)):
    print(x[0],type(x[1]),getattr(x[1],'shape',None) or str(x[1])[:400])
