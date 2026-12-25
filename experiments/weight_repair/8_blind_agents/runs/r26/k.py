exec(open("i.py").read().split("m=M.load()\nfor a,b,T")[0])
m=M.load()
for a,b,T in log: cap(m,a,b,T)
print("cur",stat(m))
def nocomp(n,a,T):
    A=dict(n.named_modules())[a];r=A.weight.abs().flatten(1).amax(1);s=torch.clamp(T/r.clamp(min=1e-12),max=1);A.weight*=s.view(-1,1,1,1);A.bias*=s
def clip(n,a,b,T): dict(n.named_modules())[a].weight.clamp_(-T,T)
for a,b,r in P[:2]+P[3:4]:
    w=dict(m.named_modules())[a].weight.abs().max().item()
    for name,fn in [("cap",lambda n,T:cap(n,a,b,T)),("nocomp",lambda n,T:nocomp(n,a,T)),("clip",lambda n,T:clip(n,a,b,T))]:
        for f in [.8,.6,.45,.3,.2]:
            n=copy.deepcopy(m);fn(n,w*f);s=stat(n)
            if s[0]<3.25: print(a,name,round(w*f,2),s,"float",ev(n,0),flush=True)
