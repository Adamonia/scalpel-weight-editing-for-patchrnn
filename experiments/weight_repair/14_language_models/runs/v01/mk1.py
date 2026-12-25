import torch,json
import model as M
m=M.load();c=torch.load("cle.pt");E=[]
for n,l in m.named_modules():
    if not isinstance(l,(M.Conv,M.Lin)):continue
    a=l.weight.data.double();b=c["W"][n].double()
    # b = so[:,None]*a*si[None] ; recover by bias / ratios
    r=(b/a);r[a.abs()<1e-7]=float("nan");R=r.flatten(2).nanmedian(2)[0] if r.dim()==4 else r
    if R.shape[1]==1: so=torch.nan_to_num(R[:,0],nan=1.);si=None
    else:
        so=torch.ones(R.shape[0]).double();si=torch.ones(R.shape[1]).double()
        for _ in range(30):
            so=torch.nan_to_num((R/si).nanmedian(1)[0],nan=1.);si=torch.nan_to_num((R/so[:,None]).nanmedian(0)[0],nan=1.)
    chk=a*so.view(-1,*[1]*(a.dim()-1))
    if si is not None: chk=chk*si.view(1,-1,*[1]*(a.dim()-2))
    err=(chk-b).abs().max()/b.abs().max()
    sb=torch.where(l.bias.abs()>1e-7,c["B"][n].double()/l.bias.data.double(),torch.ones(()).double())
    if err>1e-5:print("recheck",n,err.item())
    for nm,ax,s in ((".weight",0,so),(".weight",1,si),(".bias",0,sb)):
        if s is not None and (s-1).abs().max()>1e-9:E.append(dict(op="vector",name=n+nm,axis=ax,mode="scale",values=s.tolist()))
json.dump(E,open("cle.json","w"));print(len(E))
