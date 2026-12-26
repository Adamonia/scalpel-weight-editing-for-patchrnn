from model import *
m=load()
for n,mod in m.named_modules():
    if isinstance(mod,(Conv,Lin)):
        w=mod.weight.detach();u=torch.unique(w)
        s=(w.max()-w.min())/63
        print(n,"lv %d"%len(u),"nlo %d nhi %d"%((w==w.min()).sum(),(w==w.max()).sum()),"lo %.3f hi %.3f"%(w.min(),w.max()),"2nd %.3f %.3f"%(u[1],u[-2]),"zfrac %.2f"%(w==0).float().mean(),"mean %.4f std %.3f"%(w.mean(),w.std()))
b=m.classifier.bias;print(b.min(),b.max(),b.mean(),b.std())
