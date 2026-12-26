import torch,numpy as np,model as M,json
torch.set_num_threads(1)
m=M.load();x,y,c,t=M.diag()
bn=[(n,b) for n,b in m.named_modules() if isinstance(b,torch.nn.BatchNorm2d)]
for n,b in bn:
    b.train();b.momentum=None;b.reset_running_stats()
with torch.no_grad():
    for i in range(0,300,100): M.forward(m,x[i:i+100])
E=[dict(op="vector",name=n+"."+k,axis=0,mode="set",values=getattr(b,k).tolist()) for n,b in bn for k in ("running_mean","running_var")]
json.dump(E,open("recal.json","w"));print(len(E))
