import numpy as np,torch,collections
import model as M
m=M.load();X,y,names,text=M.diag();y=np.array(y)
def acc(): p=M.forward(m,X).argmax(1).numpy();return (p==y).mean(),collections.Counter(p).most_common(2)
def cls(sel):
    for n,x in m.named_modules():
        if isinstance(x,(torch.nn.Linear,torch.nn.Embedding)):
            x.__class__= (M.nn.Linear if isinstance(x,torch.nn.Linear) else M.nn.Embedding) if sel(n) else (M.RLin if isinstance(x,torch.nn.Linear) else M.REmb)
cls(lambda n:True);print("noround all",acc())
cls(lambda n:"down" in n);print("float down only",acc())
cls(lambda n:"down" not in n);print("float all but down",acc())
