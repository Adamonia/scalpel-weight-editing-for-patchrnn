import model as M,numpy as np,collections
X,y,c,t=M.diag();y=np.array(y);p=np.load("float_logits.npy").argmax(1)
for (a,b),k in collections.Counter((a,b) for a,b in zip(y,p) if a!=b).most_common(14): print(k,c[a],"->",c[b])
