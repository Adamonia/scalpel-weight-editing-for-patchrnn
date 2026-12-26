from model import *
m=load();x,y,c,t=diag()
with torch.no_grad():
    out=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)])
print("acc",(out.argmax(1).numpy()==np.array(y)).mean())
# per-weight stats: range/quant error per tensor
for n,mod in m.named_modules():
    if isinstance(mod,(Conv,Lin)):
        w=mod.weight.detach();a=w.flatten(1).abs().amax(1);st=w.flatten(1).norm(dim=1)
        e=(stored(w)-w).norm()/w.norm()
        print(n,tuple(w.shape),"qerr %.3f"%e,"max %.2f med %.3f"%(a.max(),a.median()),"min %.2f"%w.min(),"rownorm max/med %.1f"%(st.max()/st.median()),"zero %d"%(st<1e-6).sum())
