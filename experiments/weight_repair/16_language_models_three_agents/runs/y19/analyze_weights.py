import torch,sys
sys.path.insert(0,"/home/claude/runs14/y19")
torch.set_num_threads(1)
sd=torch.load("/home/claude/runs14/y19/weights.pt",weights_only=True,mmap=True)
print("n tensors",len(sd))
for k,v in sd.items():
    v=v.float()
    if v.numel()<2: 
        print(k,tuple(v.shape),float(v.reshape(-1)[0])); continue
    a=v.abs()
    if v.dim()==2 and ("emb" in k or "out" in k or k.endswith("weight") and v.shape[0]<=2000):
        pass
    nz=(v==0).float().mean().item()
    flag=""
    if not torch.isfinite(v).all(): flag+=" NONFINITE"
    print(f"{k} {tuple(v.shape)} max={a.max():.4g} mean={a.mean():.4g} std={v.std():.4g} zerofrac={nz:.3f}{flag}")
