from model import *
m=load();x,y,cn,t=diag();X=torch.from_numpy(np.asarray(x));y=torch.as_tensor(np.asarray(y)).long()
with torch.no_grad():
    l=forward(m,x);p=l.argmax(1);print(x.shape,(p==y).float().mean())
    C=torch.zeros(10,10,dtype=int)
    for a,b in zip(y,p):C[a,b]+=1
    print(C)
    h=X.unsqueeze(1)*5
    for i,mod in enumerate(m.f):
        h=mod(h)
        if isinstance(mod,nn.BatchNorm1d):
            pre=inp
            mu=pre.mean((0,2));v=pre.var((0,2))
            zm=(mu-mod.running_mean)/mod.running_var.sqrt();r=v/mod.running_var
            print(i,"zm",zm.abs().max().item(),"ratio q",np.round(np.quantile(r.numpy(),[0,.05,.5,.95,1]),3))
            print(" top zm",zm.abs().topk(4).indices.tolist(),np.round(zm[zm.abs().topk(4).indices].numpy(),2),"gamma",np.round(np.quantile(mod.weight.numpy(),[0,.5,1]),3),"beta",np.round(np.quantile(mod.bias.numpy(),[0,.5,1]),3))
        inp=h
    for n,pm in m.state_dict().items():
        if pm.dim()>1:
            nr=pm.flatten(1).norm(dim=1)
            print(n,tuple(pm.shape),"rownorm",np.round(np.quantile(nr.numpy(),[0,.05,.5,.95,1]),3),"argmin/max",int(nr.argmin()),int(nr.argmax()),"absmax",pm.abs().max().item())
    print("fc bias",m.fc.bias)
