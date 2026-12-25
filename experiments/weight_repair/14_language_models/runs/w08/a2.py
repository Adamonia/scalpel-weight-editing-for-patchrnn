import model as M,torch,numpy as np,collections
m=M.load();X,y,c,t=M.diag();y=np.array(y);O=M.forward(m,X);p=O.argmax(1).numpy()
np.save("base_logits.npy",O.numpy())
print("acc",(p==y).mean(),"n classes",len(set(y)));print(collections.Counter(p.tolist()).most_common(12));print("labels",collections.Counter(y.tolist()).most_common(6))
print("conf",O.softmax(1).max(1).values.mean())
for (a,b),k in collections.Counter((a,b) for a,b in zip(y,p) if a!=b).most_common(25): print(k,c[a],"->",c[b])
print(t[:5] if t is not None else None)
