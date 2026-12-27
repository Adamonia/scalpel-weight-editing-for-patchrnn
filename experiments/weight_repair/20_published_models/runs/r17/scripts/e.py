exec(open('c.py').read().split("t=time.time()")[0])
ev("base")
for li,n in [(2,747),(2,2771),(1,1072),(1,1642),(3,658),(3,3001),(4,2189),(4,2958),(5,2120),(0,1237)]:
    l=m.layers[li];w=l.down.weight[:,n].clone()
    for s in (0,-1,0.3):
        l.down.weight[:,n]=w*s;ev(f"L{li} n{n} x{s}")
    l.down.weight[:,n]=w
for li,l in enumerate(m.layers):
    for nm in ("o","down"):
        mod=getattr(l,nm);w,b=mod.weight.clone(),mod.bias.clone()
        for s in (0.5,2):
            mod.weight.copy_(w*s);mod.bias.copy_(b*s);ev(f"L{li} {nm} x{s}")
        mod.weight.copy_(w);mod.bias.copy_(b)
# activation stats of ffn neurons
acts={}
for li,l in enumerate(m.layers):
    l.down.register_forward_pre_hook(lambda mod,i,li=li:acts.setdefault(li,[]).append(i[0][:,0].clone()))
forward(m,X,50)
for li in range(6):
    a=torch.cat(acts[li]);nrm=m.layers[li].down.weight.norm(dim=0)
    c=a.std(0)*nrm; t=c.topk(5); print(li,[(int(i),round(v.item(),2),round(a[:,i].mean().item(),2),round((a[:,i]>0.1).float().mean().item(),2)) for v,i in zip(*t)],round(c.median().item(),3))
