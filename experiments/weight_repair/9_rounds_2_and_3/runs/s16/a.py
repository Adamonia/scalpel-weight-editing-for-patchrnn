from model import *
m=load();x,y,names,t=diag()
print(x.shape,x.dtype,x.std(),np.bincount(y),names)
with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
print((p==y).mean())
C=np.zeros((10,10),int)
for a,b in zip(y,p):C[a,b]+=1
print(C)
for k,v in m.state_dict().items():
    v=v.float()
    if v.dim()==0: print(k,v.item());continue
    r=v.reshape(v.shape[0],-1).norm(dim=1)
    print(k,tuple(v.shape),"mean %.3g std %.3g min %.3g max %.3g"%(v.mean(),v.std(),v.min(),v.max()),"| ch norm med %.3g min %.3g max %.3g"%(r.median(),r.min(),r.max()))
# per-layer BN stats vs data, activations
h=torch.from_numpy(x).unsqueeze(1)*5
with torch.no_grad():
    for i,l in enumerate(m.f):
        if isinstance(l,nn.BatchNorm1d):
            mu=h.mean((0,2));va=h.var((0,2))
            z=(mu-l.running_mean)/l.running_var.sqrt();q=va/l.running_var
            print("BN",i,"meanz",z.abs().median().item(),"ratio med",q.median().item())
            for c in range(len(mu)):
                if z[c].abs()>1 or q[c]>3 or q[c]<.2: print("  ch",c,"z %.2f ratio %.3g g %.3g b %.3g rm %.3g rv %.3g"%(z[c],q[c],l.weight[c],l.bias[c],l.running_mean[c],l.running_var[c]))
        h=l(h)
        if isinstance(l,nn.ReLU):
            f=(h>0).float().mean((0,2));print("relu",i,"frac>0 min",f.min().item(),"max",f.max().item(),"dead",(f<.005).nonzero().ravel().tolist())
