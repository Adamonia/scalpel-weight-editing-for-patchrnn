import torch,model
from a1 import run,y
q=model.stored;torch.set_printoptions(precision=2,sci_mode=False,linewidth=180)
m=model.load();model.stored=lambda w,bits=6:w;P=dict(m.named_modules())
d={}
for n in('conv_stem','blocks.0.0.conv_dw','blocks.1.0.conv_dw'):
    P[n].register_forward_hook(lambda mod,i,o,n=n:d.setdefault(n,[]).append(o.transpose(0,1).flatten(1)[:,::7]))
run(m)
for n,v in d.items():
    v=torch.cat(v,1)[:48];w=P[n].weight.data
    print(n,'cols: ch, weight range, min, p0.1, p99.9, max, frac>6, frac<0')
    k=v.shape[1];s=v.sort(1)[0]
    print(torch.stack([torch.arange(len(v)).float(),w.flatten(1).abs().amax(1)[:48],s[:,0],s[:,k//1000],s[:,-k//1000],s[:,-1],(v>6).float().mean(1),(v<0).float().mean(1)],1))
m2=model.load();m2.load_state_dict(torch.load('fixed.pt'));P=dict(m2.named_modules())
for n,k in P.items():
    if isinstance(k,(model.Conv,model.Lin)):
        model.stored=lambda w,bits=6:w if w is k.weight else q(w)
        print(n,'float-this acc %.3f'%(run(m2).argmax(1).numpy()==y).mean(),flush=True)
