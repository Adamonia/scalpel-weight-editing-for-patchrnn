import sys
sys.path.insert(0,"/home/claude/runs14/y22")
import torch
import model as M
m=M.load()
sd=m.state_dict()
def z_report(name,t):
    t=t.double(); n=t.norm(dim=1) if t.dim()==2 else t.abs()
    med=n.median(); mad=(n-med).abs().median()*1.4826+1e-12
    z=(n-med)/mad; mx=int(z.abs().argmax())
    return float(z.abs().max()), mx, float(n[mx]), float(med)
out=[]
for L in range(12):
    p=f"layers.{L}."
    for k in ["q","k","v","o"]:
        W=sd[p+k+".weight"].double()
        heads=W.view(12,64,768) if k!="o" else W.view(768,12,64).permute(1,0,2)
        hn=heads.reshape(12,-1).norm(dim=1)
        out.append((L,k+"-head", round(float(hn.max()/hn.median()),2), round(float(hn.min()/hn.median()),2), int(hn.argmax()), int(hn.argmin())))
    for k in ["up","down"]:
        W=sd[p+k+".weight"]
        s,mx,v,med=z_report(k,W if k=="up" else W.T)
        out.append((L,k+"-neuron-z",round(s,1),mx,round(v,3),round(med,3)))
for o in out: print(o)
