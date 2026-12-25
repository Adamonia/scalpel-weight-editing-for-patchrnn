import torch,numpy as np,json
exec(open("a6.py").read().split('rep("base"')[0])
D=lambda k,i,j:float((torch.load("O.pt")[y==k][:,i]-torch.load("O.pt")[y==k][:,j]).mean())
g1=(D(136,136,137)+D(137,136,137))/2; g2=(D(138,138,137)+D(137,138,137))/2
d=4*a; d138=float(d[138]); d[137]=g2+d138; d[136]=d[137]-g1
print("gaps",g1,g2,"delta 136,137,138",d[136:139]);rep("e1",W0,b0+d)
json.dump([{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":[round(float(v),5) for v in d]}],open("e1.json","w"))
