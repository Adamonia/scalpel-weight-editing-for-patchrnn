import torch,numpy as np,model as M,json
A=0.7
x,y,_,_=M.diag();x=np.asarray(x)[np.random.RandomState(0).permutation(300)]
m=M.load();O=M.stored;C={}
def fast(w,bits=6):
    if id(w) not in C: C[id(w)]=O(w).detach()
    return C[id(w)]
M.stored=fast
B=[(n,k) for n,k in m.named_modules() if isinstance(k,torch.nn.BatchNorm2d)]
old={n:(k.running_mean.clone(),k.running_var.clone()) for n,k in B}
for n,k in B: k.train();k.reset_running_stats();k.momentum=None
with torch.no_grad():
    for i in range(0,300,50): M.forward(m,x[i:i+50])
E=[]
for n,k in B:
    for j,s in enumerate(("running_mean","running_var")):
        E.append(dict(op="vector",name=f"{n}.{s}",axis=0,mode="set",values=(old[n][j]*(1-A)+getattr(k,s)*A).tolist()))
json.dump(E,open(M.HERE+"bn.json","w"));print(len(E))
