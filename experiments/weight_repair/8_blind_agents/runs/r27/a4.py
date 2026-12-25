import json,torch
import a3_lib as A
c=round(1/A.deg.mean().item(),4)
A.rep('c=1/mean degree=%.4f'%c,A.run(A.m,(c,c,c)))
for v in ((c,c,1),(c,1,1),(1,c,c)): A.rep(str(v),A.run(A.m,v))
for t,L in (('base',A.run(A.m)),('fix',A.run(A.m,(c,c,c))),('cap2',A.run(A.m,cap=2))):
  print(t,'NLL',A.F.cross_entropy(L[A.X],A.y).item(),'median top margin',(lambda s:(s[:,0]-s[:,1]).median().item())(L.topk(2,1)[0]))
json.dump([{"op":"tensor","name":"nb.%d.weight"%i,"mode":"scale","value":c,"index":[None,None]} for i in range(3)],open('edit.json','w'))
