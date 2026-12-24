"""Diagnostic after the blind runs (not planned): what did my ReLU6 -> ReLU replacement cost? Same 400 sealed photos."""
import quant as Q,numpy as np,torch,torch.nn as nn,json
X=Q.images();p=np.random.default_rng(0).permutation(1000);H=p[600:];XH=X[H];o={}
for name in Q.CK:
    m=Q.build(name)
    for act in('relu','relu6'):
        if act=='relu6':
            for n,x in list(m.named_modules()):
                for k,c in list(x.named_children()):
                    if isinstance(c,nn.ReLU): setattr(x,k,nn.ReLU6())
        for mode,bits in(('float',0),('channel',7),('channel',6),('tensor',7),('tensor',6)):
            if act=='relu' and mode!='float': continue
            Q.QConv.mode=mode;Q.QConv.bits=bits or 8;z=Q.run(m,XH).argmax(1);o[f'{name}|{act}|{mode}|{bits}']=z;print(name,act,mode,bits,'%.1f'%(100*np.mean(z==H)),flush=True)
np.savez_compressed('out/relu6.npz',y=H,**o)
