exec(open("e.py").read().split("m0=M.load()")[0])
def cap(m,a,b,T):
    d=dict(m.named_modules());A,B=d[a],d[b];n=A.weight.shape[0]
    r1=A.weight.abs().flatten(1).amax(1); s=torch.clamp(T/r1.clamp(min=1e-12),max=1)
    A.weight*=s.view(-1,1,1,1);A.bias*=s
    if B.groups>1: B.weight/=s.view(-1,1,1,1)
    else: B.weight/=s.view(1,-1,1,1)
    w=A.weight
for a,b,relu in P:
    for T in [4,3,2,1.5,1,0.7,0.5,0.3,0.15,0.08]:
        m=M.load();d=dict(m.named_modules())
        if T>=d[a].weight.abs().max(): continue
        cap(m,a,b,T);print(a,T,"float",ev(m,0),"q",ev(m,1),flush=True)
