import torch,numpy as np,model as M,json,sys
pr=float(sys.argv[1]);mode=sys.argv[2]
m=M.load();x,y,cn,t=M.diag();y=np.array(y)
with torch.no_grad(): L=m(M.pack(list(x))).numpy()
own=L[range(300),y];C=np.bincount(y,minlength=193);S=np.bincount(y,own,minlength=193)
l=np.where(C>0,S/np.maximum(C,1),pr)
if mode=='scale':
    v=(10/np.clip(l,2,12)).tolist();e=[{"op":"vector","name":n,"axis":0,"mode":"scale","values":v} for n in("out.weight","out.bias")]
else: e=[{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":(10-l).tolist()}]
json.dump(e,open(sys.argv[3],"w"))
