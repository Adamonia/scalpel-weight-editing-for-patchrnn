import torch,time
torch.set_num_threads(1)
import model as M
m=M.load();m.eval()
d=M.diag();y=torch.as_tensor(d[1])
t=time.time()
with torch.no_grad(): o=M.forward(m,d[0])
print('acc',(o.argmax(-1)==y).float().mean().item(),'sec',time.time()-t)
torch.save(o,'base_logits.pt')
print('pred counts',torch.bincount(o.argmax(-1),minlength=100).tolist())
for n,k in m.named_modules():
    if isinstance(k,(torch.nn.Conv2d,torch.nn.Linear)):
        w=k.weight.data;q=M.stored(w)
        r=w.flatten(1).norm(dim=1);e=(q-w).flatten(1).norm(dim=1)/r.clamp(min=1e-9)
        print(f"{n:24s}{str(tuple(w.shape)):20s} std {w.std():.4f} min {w.min():.3f} max {w.max():.3f} row {r.min():.3f}/{r.median():.3f}/{r.max():.3f}@{r.argmax()} qerr {((q-w).norm()/w.norm()):.3f} rowmed {e.median():.2f} max {e.max():.2f}")
    elif isinstance(k,torch.nn.BatchNorm2d):
        g=k.weight.data;v=k.running_var
        print(f"  {n:22s} g {g.min():.3f}/{g.median():.3f}/{g.max():.3f} b {k.bias.min():.2f}/{k.bias.max():.2f} mu {k.running_mean.min():.2f}/{k.running_mean.max():.2f} var {v.min():.2e}/{v.median():.2e}/{v.max():.2e}")
