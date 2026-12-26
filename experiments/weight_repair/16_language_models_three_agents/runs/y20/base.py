import model as M,torch,numpy as np,collections
m=M.load();X,y,names,txt=M.diag();y=torch.tensor(y)
O=M.forward(m,X);p=O.argmax(1);print("quant acc",(p==y).float().mean().item(),"nll",torch.nn.functional.cross_entropy(O,y).item())
cp=collections.Counter(p.tolist());print("top pred",cp.most_common(8));print("labels",collections.Counter(y.tolist()).most_common(5),len(set(y.tolist())))
for i in range(300):
    if p[i]!=y[i] and i%4==0: print(txt[i] if txt else "",names[y[i]],"->",names[p[i]])
for x in m.modules():
    if type(x) is M.RLin: x.__class__=torch.nn.Linear
    if type(x) is M.REmb: x.__class__=torch.nn.Embedding
O=M.forward(m,X);print("float acc",(O.argmax(1)==y).float().mean().item(),"nll",torch.nn.functional.cross_entropy(O,y).item())
