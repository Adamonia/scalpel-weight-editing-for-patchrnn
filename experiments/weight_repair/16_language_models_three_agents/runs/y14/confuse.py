import torch,numpy as np,collections,model as M
torch.set_num_threads(1)
m=M.load()
x,y,names,text=M.diag();y=np.array(y)
with torch.no_grad(): lg=M.forward(m,x)
p=lg.argmax(1).numpy()
pairs=collections.Counter((int(a),int(b)) for a,b in zip(y,p) if a!=b)
print("top confusions (true->pred):")
for (a,b),c in pairs.most_common(12): print(names[a],"->",names[b],c)
print("acc by class count mean: ", (p==y).mean())
# which classes are predicted but never true, and frequency of predictions
pc=collections.Counter(p.tolist()); tc=collections.Counter(y.tolist())
over=[(names[c],pc[c],tc.get(c,0)) for c in pc if pc[c]>tc.get(c,0)+2]
print("over-predicted:",over[:15])
# mean prob mass per output class
pr=torch.softmax(lg,1).mean(0).numpy()
print("max mean prob",pr.max(),names[int(pr.argmax())],"min", pr.min())
