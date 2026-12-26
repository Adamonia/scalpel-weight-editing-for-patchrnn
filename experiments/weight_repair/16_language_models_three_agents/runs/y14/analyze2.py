import torch,numpy as np,collections,model as M
m=M.load()
x,y,names,text=M.diag()
with torch.no_grad():
    lg=M.forward(m,x)
p=lg.argmax(1).numpy();y=np.array(y)
sd=m.state_dict()
for k in ["layers.9.down.weight","layers.10.down.weight","layers.11.down.weight","layers.9.norm2.weight","layers.10.norm2.weight","layers.11.norm2.weight","layers.11.norm2.bias","out.weight","out.bias","layers.11.down.bias"]:
    t=sd[k].float();print(k,tuple(t.shape),"std %.4f absmax %.3f"%(t.std(),t.abs().max()))
w=sd["out.weight"].float();b=sd["out.bias"].float()
print("row norms min/max",w.norm(dim=1).min().item(),w.norm(dim=1).max().item())
print("row norms outliers",[(i,round(v,3)) for i,v in enumerate(w.norm(dim=1).tolist()) if v>1.5*w.norm(dim=1).median().item() or v<0.6*w.norm(dim=1).median().item()][:20])
print("bias",[(i,round(v,3)) for i,v in enumerate(b.tolist()) if abs(v)>0.3][:20])
pc=collections.Counter(p.tolist());print("pred counts top",pc.most_common(8))
print("classes never predicted",[i for i in range(167) if pc.get(i,0)==0][:40])
print("n true classes",len(set(y.tolist())))
acc_c={}
for c in set(y.tolist()):
    idx=y==c;acc_c[c]=(p[idx]==c).mean()
bad=sorted(acc_c.items(),key=lambda kv:kv[1])[:15]
print("worst classes",[(c,round(a,2),int((y==c).sum())) for c,a in bad])
print("class names sample",names[:5] if names else None)
print("text sample",text[:3] if text else None)
print("lengths",np.percentile([len(a) for a in x],[0,50,100]))
