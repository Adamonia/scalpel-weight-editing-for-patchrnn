from lib import *
m=M.load();g,d=groups(m)
for a in []:
    if len(a[1])>1 or len(a[0])>1: print(a)
f=None
m6=copy.deepcopy(m)
for n,mod in list(m6.named_modules()):
    for k,ch in list(mod.named_children()):
        if isinstance(ch,nn.ReLU): setattr(mod,k,nn.ReLU6())

def rng(l,dim):
    w=l.weight; return w.abs().transpose(0,dim).flatten(1).max(1)[0]
def cle(m,it=40,res=True):
    g,d=groups(m)
    with torch.no_grad():
        for _ in range(it):
            for W,R in g:
                if not res and (len(W)>1 or len(R)>1): continue
                dw=lambda n:n.endswith("conv_dw")
                a=torch.stack([rng(d[n],0)/d[n].weight.abs().max() for n in W]).max(0)[0]
                b=torch.stack([rng(d[n],0 if dw(n) else 1)/d[n].weight.abs().max() for n in R]).max(0)[0]
                s=(b/a).sqrt();s[(a<1e-4)|(b<1e-4)]=1   # multiply writer by s
                s=s.clamp(1e-3,1e3)
                for n in W:
                    d[n].weight.mul_(s.view(-1,1,1,1));d[n].bias.mul_(s)
                for n in R:
                    l=d[n]; l.weight.div_(s.view(-1,1,1,1) if dw(n) else s.view(*([1,-1]+[1]*(l.weight.dim()-2))))
    return m
if __name__=="__main__":
  for res in (0,1):
    e=cle(copy.deepcopy(m),res=res);print("res",res,"float",acc(ev(e,False)),"quant",acc(q:=ev(e)),"mse",(q-f).pow(2).mean().item())
    print([round(((Q(l.weight)-l.weight).norm()/l.weight.norm()).item(),3) for n,l in e.named_modules() if hasattr(l,"weight")])
  torch.save(e.state_dict(),"cle.pt")
