import torch,numpy as np,model as M,time,json
t=time.time();x,y,_,_=M.diag();y=np.asarray(y);x=np.asarray(x);M.stored=lambda w,bits=5:w
bns=lambda m:[(n,k) for n,k in m.named_modules() if isinstance(k,torch.nn.BatchNorm2d)]
def stats(idx,bs):
    m=M.load();B=bns(m)
    for _,k in B:k.reset_running_stats();k.momentum=None;k.train()
    with torch.no_grad():
        for j in range(len(idx)//bs): M.forward(m,x[idx[j::len(idx)//bs]])
    return {n:(k.running_mean.clone(),k.running_var.clone()) for n,k in B}
def put(m,st,am,av):
    for n,k in bns(m):
        ok=k.running_var>1e-6   # leave dead channels alone
        k.running_mean[ok]=(k.running_mean+am*(st[n][0]-k.running_mean))[ok]
        k.running_var[ok]=(k.running_var+av*(st[n][1]-k.running_var))[ok].clamp(min=1e-6)
    return m
def acc(m,idx):
    with torch.no_grad(): l=torch.cat([M.forward(m,x[idx[i:i+50]]) for i in range(0,len(idx),50)])
    return (l.argmax(1).numpy()==y[idx]).mean()
r=np.random.RandomState(0).permutation(300);h=[r[:150],r[150:]]
S=[stats(q,75) for q in h]
for am,av in [(0,0),(1,0),(.8,.8),(1,1)]: print("held-out mean",am,"var",av,[round(acc(put(M.load(),S[i],am,av),h[1-i]),3) for i in (0,1)],round(time.time()-t),flush=True)
st=stats(r,100);m=put(M.load(),st,1,1);E=[]
for n,k in bns(m):
    for b in ("running_mean","running_var"): E.append(dict(op="vector",name=f"{n}.{b}",axis=0,mode="set",values=getattr(k,b).tolist()))
json.dump(E,open("bn.json","w"));print("all 300, diag acc",acc(m,r),round(time.time()-t))
