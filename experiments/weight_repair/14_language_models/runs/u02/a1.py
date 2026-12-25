import torch,time,model as M,numpy as np
m=M.load();x,y,c,_=M.diag();y=torch.as_tensor(np.asarray(y));print(np.asarray(x).shape,len(y))
Q=M.stored
def run(mm=m):
    with torch.no_grad(): return torch.cat([M.forward(mm,x[i:i+50]) for i in range(0,300,50)])
def acc(l): return (l.argmax(1)==y).float().mean().item()
if __name__=="__main__":
    t=time.time();lq=run();print('stored',acc(lq),time.time()-t,flush=True)
    M.stored=lambda w,bits=7:w
    lf=run();print('float',acc(lf),flush=True);torch.save((lq,lf),'logits.pt')
    M.stored=lambda w,bits=7:Q(w,8);print('8bit',acc(run()),flush=True)
    M.stored=Q
    # per-layer relative quantization noise, worst channels; weight range outliers
    for n,k in m.named_modules():
        if hasattr(k,'weight'):
            w=k.weight.data.flatten(1);q=Q(k.weight.data).flatten(1);r=w.abs().amax(1);e=((q-w).norm(dim=1)/w.norm(dim=1))
            r0=w.abs().amax(0) if w.shape[1]>9 else r
            print(f"{n:24s} err {(q-w).norm()/w.norm():.3f} chan-err med {e.median():.3f} max {e.max():.3f} | out max/med {r.max()/r.median():.1f} in max/med {r0.max()/r0.median():.1f} | dead {int((q.norm(dim=1)==0).sum())} step {((k.weight.max()-k.weight.min())/127):.4f}")
