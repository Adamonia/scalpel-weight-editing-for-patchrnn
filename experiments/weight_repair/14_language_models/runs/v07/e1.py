import torch,model,json
torch.set_num_threads(1);m=model.load();X,y,c,_=model.diag();E=[]
for i in (1,4,7,10):
    a={};h=m.f[i].register_forward_hook(lambda s,x,o:a.__setitem__(0,x[0]))
    with torch.no_grad(): model.forward(m,X)
    h.remove();x=a[0];b=m.f[i];b.running_mean.copy_(x.mean((0,2)));b.running_var.copy_(x.var((0,2)))
    for n in("running_mean","running_var"):E.append(dict(op="vector",name=f"f.{i}.{n}",axis=0,mode="set",values=getattr(b,n).tolist()))
json.dump(E,open("e1.json","w"))
