import torch,model,collections
sd=torch.load("weights.pt",weights_only=True,mmap=True)
x,y,c,t=model.diag()
print(len(c),c[:20],len(x),t[:3] if t else t)
for k,v in sd.items():
    f=v.float()
    print(k,tuple(v.shape),v.dtype,"std %.4g max %.4g mean %.3g"%(f.std() if f.numel()>1 else 0,f.abs().max(),f.mean()))
