# held-out rounding error (even samples calibrate, odd samples test), first token left out, output centred; float activations
import fix as Fx
from fix import *
Fx.STAT.clear()
@torch.no_grad()
def t():
    C={};mods={f"{n}.{k}":getattr(getattr(lm.layers[n],a),k) for n in(1,3,10,20,30) for a,k in(("self_attn","q_proj"),("self_attn","o_proj"),("mlp","up_proj"),("mlp","down_proj"))}
    hs=[v.register_forward_pre_hook(lambda md,a,k=k:C.setdefault(k,[]).append(a[0])) for k,v in mods.items()]
    for i in range(0,300,50):
        run(m,X[i:i+50])
        Ln=max(len(x) for x in X[i:i+50]);M=torch.tensor([[1]*len(x)+[0]*(Ln-len(x)) for x in X[i:i+50]]).bool()
        for k in C: x=C[k][-1];C[k][-1]=(x[0::2][M[0::2]],x[1::2][:,1:][M[1::2][:,1:]])
    [h.remove() for h in hs]
    for k,v in mods.items():
        W=v.weight;a=torch.cat([x[0] for x in C[k]]);b=torch.cat([x[1] for x in C[k]]);H=a.T@a/len(a);h=H.diag();md=(h.median()/h.mean()).item()
        b=b-b.mean(0);T=(b@W.T).square().sum();er=lambda Q:"%.3f"%((b@(Q-W).T).square().sum()/T).item()
        Fx.STAT.clear();r=[er(plain(W,h))]
        ds=(.03,.3*md,.03*md,.003*md)
        if W.shape[1]>2000: ds=(.03,.3*md,.03*md)
        for d in ds: r.append(er(gptq(W,H,d)))
        print(k,"n%d med/mean h %.4f"%(len(a),md),"plain",r[0],"gptq damp .03mean/.3med/.03med/.003med",*r[1:],Fx.STAT,"%.0fs"%(time.time()-t0),flush=True)
t()
