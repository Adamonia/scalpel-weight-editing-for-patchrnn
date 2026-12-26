# full-diag BN statistics (mean of halves, pooled variance) -> edit file
import torch,json
from model import *
S,H=torch.load('bnstats.pt',weights_only=False);E=[]
for n,b in load().named_modules():
    if isinstance(b,nn.BatchNorm2d):
        (m1,v1),(m2,v2)=S[0][n],S[1][n];live=b.running_var>1e-8
        mu=torch.where(live,(m1+m2)/2,b.running_mean);v=torch.where(live,(v1+v2)/2+(m1-m2)**2/4,b.running_var)
        for k,z in(('running_mean',mu),('running_var',v)): E.append(dict(op='vector',name=f'{n}.{k}',axis=0,mode='set',values=z.tolist()))
json.dump(E,open('edit_bn.json','w'));print(len(E))
