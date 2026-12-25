exec(open('g.py').read().split('for eq in')[0])
exec(open('eq2.py').read())
def calib(N=100,clips=(1,.8,.6,.45,.35)):
    # per layer, label-free: clip level of weights chosen by output MSE against the float layer, then mean shift of bias
    tgt={}
    hs=[P[n].register_forward_hook(lambda mod,i,o,n=n: tgt.__setitem__(n,o.mean((0,2,3)) if o.dim()==4 else o.mean(0))) for n in names]
    ev(N,False);[h.remove() for h in hs]
    def fix(mod,i,o,n):
        x_=i[0]; w=mod.weight.data.clone(); best=None
        run=(lambda ww: mod._conv_forward(x_,ww,mod.bias)) if isinstance(mod,Conv) else (lambda ww:F.linear(x_,ww,mod.bias))
        ref=run(w)
        relu6=n.endswith(("conv_stem","conv_dw","conv_head")) or (n.endswith("conv_pw") and n!="blocks.0.0.conv_pw")
        for c in clips:
            a=w.abs().max()*c; wc=w.clamp(-a,a); out=run(q(wc))
            d=ref.mean((0,2,3) if out.dim()==4 else 0)-out.mean((0,2,3) if out.dim()==4 else 0)
            out=out+(d.view(1,-1,1,1) if out.dim()==4 else d)
            e=((out.clamp(0,6)-ref.clamp(0,6))**2 if relu6 else (out-ref)**2).mean().item()
            if best is None or e<best[0]: best=(e,c,wc)
        mod.weight.data=best[2]; chosen[n]=best[1]
        cur=mod._conv_forward(x_,q(best[2]),mod.bias) if isinstance(mod,Conv) else F.linear(x_,q(best[2]),mod.bias)
        dims=(0,2,3) if cur.dim()==4 else 0
        d=tgt[n]-cur.mean(dims); mod.bias.data+=d
        return cur+(d.view(1,-1,1,1) if cur.dim()==4 else d)
    hs=[P[n].register_forward_hook(lambda mod,i,o,n=n: fix(mod,i,o,n)) for n in names]
    with torch.no_grad(): forward(m,x[100:100+N])  if False else forward(m,x[:N])
    [h.remove() for h in hs]
import sys
for eq in [(10,6,8,1.0),(10,6,8,.7),(10,6,8,.5)]:
    for clips in [(1,.8,.6,.45,.35)]:
        m.load_state_dict(orig); equalize(*eq); chosen={}; calib(32,clips); print(eq,"q",ev(),{k:v for k,v in chosen.items() if v<1},flush=True)
        torch.save(m.state_dict(),f"cand_{eq[3]}.pt")
