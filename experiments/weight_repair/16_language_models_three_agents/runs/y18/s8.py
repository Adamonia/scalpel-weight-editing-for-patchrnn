from model import *
m=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
for k,v in m.items():
    if v.ndim!=1: continue
    v=v.float();t=torch.topk(v.abs(),3).indices
    print(k.replace("layers.",""),f"med={v.median():.3f}",[(int(i),round(float(v[i]),3)) for i in t],"neg",int((v<0).sum()))
