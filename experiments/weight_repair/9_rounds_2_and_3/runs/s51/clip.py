# trade a little ReLU6 clipping accuracy on the widest stem/dw0 rows for a finer 6-bit step, then rounding+bias correction
from lib import *
from rnd import *
lf=torch.load('lf.pt');sd0=torch.load('cle_0.001.pt');idx=torch.ones(300,dtype=bool);idx[::3]=False
ag=lambda l:(l.argmax(1)==lf.argmax(1)).float()
for T1,T2 in [(99,8),(6,99),(6,8),(4.5,8)]:
    sd={a:b.clone() for a,b in sd0.items()}
    for a,b,T in [('conv_stem','blocks.0.0.conv_dw',T1),('blocks.0.0.conv_dw','blocks.0.0.conv_pw',T2)]:
        r=sd[a+'.weight'].flatten(1).abs().amax(1);s=(T/r.clamp(min=1e-9)).clamp(max=1)
        sd[a+'.weight']*=s.view(-1,1,1,1);sd[a+'.bias']*=s
        sd[b+'.weight']/=s.view(-1,1,1,1) if 'dw' in b else s.view(1,-1,1,1)
    m.load_state_dict(sd);fl=run(False)
    H=inputs_cov(sd,[n for n,_ in mods]);qs={a:b.clone() for a,b in sd.items()}
    for n,_ in mods:
        W=sd[n+'.weight'];s,z=grid(W);qs[n+'.weight']=cd(W.flatten(1),H[n],s,z,sweeps=15 if W[0].numel()<30 else 3)[0].view_as(W)
    r,_=bias_correct(sd0 if False else sd,qs);torch.save(r,'clip_%g_%g.pt'%(T1,T2));l=run(True)
    print(T1,T2,'float acc %.3f agree %.3f | quant acc %.3f agree %.3f off-cal %.3f'%(acc(fl),ag(fl).mean(),acc(l),ag(l).mean(),ag(l)[idx].mean()),flush=True)
