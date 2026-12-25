import model,json
from model import *
m=load();x,y,names,t=diag();y=torch.as_tensor(np.asarray(y));q=model.stored
P=dict(m.named_modules())
def acc():
    with torch.no_grad(): o=torch.cat([forward(m,x[i:i+20]) for i in range(0,300,20)])
    return (o.argmax(1)==y).float().mean().item(),o
# activation maxima (after ReLU6) per channel, float model
model.stored=lambda w,bits=6:w
amax={}
acts=[n for n,v in m.named_modules() if isinstance(v,nn.ReLU6)]
def mk(n):
    def h(mod,i,o):
        v=o.amax((0,2,3)) if o.dim()==4 else o.amax(0)
        amax[n]=torch.maximum(amax.get(n,v),v)
    return h
hs=[P[n].register_forward_hook(mk(n)) for n in acts]
_,ref=acc();[h.remove() for h in hs]
print("relu6 modules",len(acts),acts[:4])
# which activation follows each conv
convs=[n for n,v in m.named_modules() if isinstance(v,(Conv,Lin))]
seq=[]; hs=[]
for n,v in m.named_modules():
    if isinstance(v,(Conv,Lin,nn.ReLU6)): hs.append(v.register_forward_hook(lambda mod,i,o,n=n:seq.append(n)))
with torch.no_grad(): forward(m,x[:1])
[h.remove() for h in hs]
after={a:b for a,b in zip(seq,seq[1:]) if b in acts}
stages=[[f"blocks.{s}.{b}" for b in range(len(m.blocks[s]))] for s in range(len(m.blocks))]
# groups: (producers, consumers, activation)
G=[]
G.append((["conv_stem","blocks.0.0.conv_dw"],None))
G=[(["conv_stem"],["blocks.0.0.conv_dw"]),(["blocks.0.0.conv_dw"],["blocks.0.0.conv_pw"])]
for s,bl in enumerate(stages):
    for b in bl:
        if s: G+= [([b+".conv_pw"],[b+".conv_dw"]),([b+".conv_dw"],[b+".conv_pwl"])]
    prod=[b+(".conv_pw" if s==0 else ".conv_pwl") for b in bl]
    cons=[b+".conv_pw" for b in bl[1:]]+([stages[s+1][0]+".conv_pw"] if s+1<len(stages) else ["conv_head"])
    G.append((prod,cons))
G.append((["conv_head"],["classifier"]))
K={n:[torch.ones(P[n].weight.shape[0]),torch.ones(P[n].weight.shape[0] if isinstance(P[n],Conv) and P[n].groups>1 else P[n].weight.shape[1])] for n in convs} # out,in scales
W={n:P[n].weight.detach().clone() for n in convs}
def cur(n):
    o,i=K[n];w=W[n]*o.view(-1,*[1]*(w_.dim()-1)) if False else W[n]
    w=W[n]*o.view(-1,*[1]*(W[n].dim()-1))
    w=w*(i.view(-1,1,1,1) if isdw(n) else i.view(1,-1,*[1]*(W[n].dim()-2)))
    return w
def isdw(n): return isinstance(P[n],Conv) and P[n].groups>1
for it in range(30):
    for prod,cons in G:
        C=W[prod[0]].shape[0]
        r1=torch.stack([cur(n).flatten(1).abs().amax(1) for n in prod]).amax(0)
        r2=torch.stack([cur(n).flatten(1).abs().amax(1) if isdw(n) else cur(n).transpose(0,1).flatten(1).abs().amax(1) for n in cons]).amax(0)
        k=torch.sqrt(r2/r1.clamp(min=1e-12))
        k[(r1<1e-4)|(r2<1e-4)]=1
        for n in prod:
            if n in after:
                a=amax[after[n]]*K[n][0]/K[n][0]  # float maxima of original scale
                now=a*K[n][0]
                lim=torch.where(a>=5.999,torch.ones(C),5.99/now.clamp(min=1e-9))
                k=torch.where(a>=5.999,torch.ones(C),torch.minimum(k,lim))
        for n in prod: K[n][0]*=k
        for n in cons:
            K[n][1]/=k
# apply
with torch.no_grad():
    for n in convs:
        P[n].weight.copy_(cur(n))
        if P[n].bias is not None and n!="classifier": P[n].bias.mul_(K[n][0])
a,o=acc();print("float after CLE",a,"maxdiff",(o-ref).abs().max().item())
model.stored=q;print("quant after CLE",acc()[0])
# bias correction, one sequential pass on 96 diag inputs
B0={n:P[n].bias.detach().clone() for n in convs}
F_={}
model.stored=lambda w,bits=6:w
hs=[P[n].register_forward_hook(lambda mod,i,o,n=n:F_.__setitem__(n,o.mean((0,2,3)) if o.dim()==4 else o.mean(0))) for n in convs]
with torch.no_grad(): forward(m,x[::5][:48])
[h.remove() for h in hs];model.stored=q
def fix(mod,i,o,n):
    d=F_[n]-(o.mean((0,2,3)) if o.dim()==4 else o.mean(0));mod.bias.data.add_(d)
    return o+d.view(1,-1,*[1]*(o.dim()-2))
hs=[P[n].register_forward_hook(lambda mod,i,o,n=n:fix(mod,i,o,n)) for n in convs[:-1]]
with torch.no_grad(): forward(m,x[::5][:48])
[h.remove() for h in hs]
a,_=acc();print("quant after CLE+BC",a)
torch.save({"K":K,"dB":{n:P[n].bias.detach()-B0[n] for n in convs}},"edit.pt")
ed=[]
for n in convs:
    o,i=K[n]
    if not torch.all(o==1):
        ed.append({"op":"vector","name":n+".weight","axis":0,"mode":"scale","values":o.tolist()})
        if n!="classifier": ed.append({"op":"vector","name":n+".bias","axis":0,"mode":"scale","values":o.tolist()})
    if not torch.all(i==1): ed.append({"op":"vector","name":n+".weight","axis":0 if isdw(n) else 1,"mode":"scale","values":i.tolist()})
json.dump(ed,open("cle.json","w"))
json.dump(ed+[{"op":"vector","name":n+".bias","axis":0,"mode":"add","values":(P[n].bias.detach()-B0[n]).tolist()} for n in convs[:-1]],open("clebc.json","w"))
