import model,json
from model import *
m=load();x,y,names,t=diag();q=model.stored
P=dict(m.named_modules())
E=torch.load("edit.pt")
convs=list(E["K"])
def isdw(n): return isinstance(P[n],Conv) and P[n].groups>1
with torch.no_grad():
    for n in convs:
        o,i=E["K"][n];w=P[n].weight
        w.mul_(o.view(-1,*[1]*(w.dim()-1)))
        w.mul_(i.view(-1,1,1,1) if isdw(n) else i.view(1,-1,*[1]*(w.dim()-2)))
        if n!="classifier": P[n].bias.mul_(o)
xs=x[1::4][:60]
def run():
    with torch.no_grad(): return torch.cat([forward(m,xs[i:i+20]) for i in range(0,60,20)]).log_softmax(1)
model.stored=lambda w,bits=6:w
st={}
def hk(mod,i,o,n): 
    d=(0,2,3) if o.dim()==4 else 0
    st[n]=(i[0].amax(d),i[0].std(d),o.std(d))
hs=[P[n].register_forward_hook(lambda mod,i,o,n=n:hk(mod,i,o,n)) for n in convs]
ref=run();[h.remove() for h in hs]
res=[]
for n in convs:
    model.stored=lambda w,bits=6,t=P[n].weight: q(w) if w is t else w
    o=run();kl=(ref.exp()*(ref-o)).sum(1).mean().item();res.append((kl,n))
for kl,n in sorted(res,reverse=True)[:12]:
    w=P[n].weight.detach();r=w.flatten(1).abs().amax(1) if isdw(n) or n=="classifier" else w.transpose(0,1).flatten(1).abs().amax(1)
    ro=w.flatten(1).abs().amax(1)
    top=ro.topk(4).indices
    im,ist,ost=st[n]
    print(n,"kl %.3f"%kl,"out range med %.3g top"%ro.median(),[("%d"%c,"%.3g"%ro[c],"outstd %.2g"%ost[c], "instd %.2g"%(ist[c] if isdw(n) else ist[w[c].flatten(1).abs().amax(1).argmax()]) ) for c in top.tolist()])
