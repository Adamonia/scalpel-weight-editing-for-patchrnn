import torch;torch.set_num_threads(1)
d=torch.load("weights.pt",weights_only=True,mmap=True)
print(len(d),{str(v.dtype) for v in d.values()})
for k,v in d.items():
    n=k.replace("lm.layers.","")
    if v.dim()==2 and v.shape[0]>50000:
        rm=torch.cat([v[i:i+8192].float().abs().amax(1) for i in range(0,len(v),8192)]);rn=torch.cat([v[i:i+8192].float().norm(dim=1) for i in range(0,len(v),8192)])
        print(n,tuple(v.shape),"EMB top rowmax",[("%.3f"%a,b) for a,b in zip(*[t.tolist() for t in rm.topk(6)])],"median rowmax %.4f"%rm.median(),"norm med %.3f max %.3f min %.3f"%(rn.median(),rn.max(),rn.min()));continue
    w=v.float();a=w.abs();m=a.max().item();s=w.std().item()
    if w.dim()==2:
        t=a.flatten().topk(4).values.tolist();z=(a<m/126).float().mean().item()
        rn=w.norm(dim=1);cn=w.norm(dim=0);r=lambda n:(n.max()/n.median()).item();q=lambda n:(n.min()/n.median()).item()
        print(n,tuple(w.shape),"std%.4f max/std%.0f zero%.3f"%(s,m/s,z),"top",["%.3f"%x for x in t],"row %.2f/%.2f col %.2f/%.2f"%(r(rn),q(rn),r(cn),q(cn)))
    else: print(n,tuple(w.shape),"mean%.4f std%.4f min%.3f max%.3f"%(w.mean(),s,w.min(),w.max()))
