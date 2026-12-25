import torch,numpy as np,collections
from a4 import L,y,T,c,h
M=L.clone();M[:,T]+=3.12;p=M.argmax(1)
print('rec tail',(p==y)[T[y]].float().mean().item(),'head',(p==y)[~T[y]].float().mean().item())
for k,n in collections.Counter((int(a),int(q)) for a,q in zip(y,p) if a!=q).most_common(14): print(n,c[k[0]],'T' if T[k[0]] else 'H','->',c[k[1]],'T' if T[k[1]] else 'H',[round((M[i,k[1]]-M[i,k[0]]).item(),1) for i in ((y==k[0])&(p==k[1])).nonzero().flatten()][:12])
