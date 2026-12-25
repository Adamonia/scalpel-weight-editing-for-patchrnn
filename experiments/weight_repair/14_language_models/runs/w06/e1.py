import torch,json,numpy as np,model as M
X,y,c,t=M.diag();y=np.array(y);Z=torch.load("feat.pt")
w=torch.load("weights.pt",weights_only=True,mmap=True);W=w["out.weight"].float();b=w["out.bias"].float()
s=(.8/W.norm(dim=1))**1.5
json.dump([{"op":"vector","name":"out.weight","axis":0,"mode":"scale","values":s.tolist()}],open("e1.json","w"))
O=Z@(W*s[:,None]).T+b;p0=O.argmax(1).numpy()
d=(O[:,138]-O[:,137]).numpy();print(np.sort(d[y==137]).round(1),np.sort(d[y==138]).round(1))
for a in [0,.5,1,1.5,2,2.5,3,3.5,4]:
  Q=O.clone();Q[:,138]+=a;p=Q.argmax(1).numpy();cl=np.unique(y)
  print(a,"acc%.3f bal%.3f"%((p==y).mean(),np.mean([(p[y==k]==k).mean() for k in cl])),"r138 %.2f r137 %.2f"%((p==138)[y==138].mean(),(p==137)[y==137].mean()),"others stolen",((p==138)&(y!=138)&(y!=137)&(p0==y)).sum())
