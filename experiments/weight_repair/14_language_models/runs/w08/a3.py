import model as M,torch,numpy as np,torch.nn as nn,time
m=M.load();X,y,c,t=M.diag();y=np.array(y)
mods=[(n,x) for n,x in m.named_modules() if type(x) in(M.RLin,M.REmb)]
def fl(x,on): x.__class__={nn.Linear:M.RLin,M.RLin:M.RLin,nn.Embedding:M.REmb,M.REmb:M.REmb}[type(x)] if on else (nn.Linear if isinstance(x,nn.Linear) else nn.Embedding)
def acc(): 
    O=M.forward(m,X);return round(float((O.argmax(1).numpy()==y).mean()),3),round(float(O.softmax(1).max(1).values.mean()),3)
for n,x in mods: fl(x,False)
t0=time.time();print("float",acc(),time.time()-t0,flush=True)
np.save("float_logits.npy",M.forward(m,X).numpy())
def grp(name,f,q):   # q: quantize only group in float net ; else float only group in quantized
    for n,x in mods: fl(x,f(n)==q)
    print(name,"only quantized" if q else "only float",acc(),flush=True)
for k in ["word","pos",".q",".k",".v",".o",".up",".down","out"]:
    f=(lambda n:n==k) if k in("word","pos","out") else (lambda n:n.endswith(k) and n.startswith("layers"))
    grp(k,f,True); grp(k,f,False)
