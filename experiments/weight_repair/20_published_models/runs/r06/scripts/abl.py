import numpy as np,torch,model as M
m=M.load();X,y,n,t=M.diag();y=torch.tensor(y)
S=m.state_dict()
def ev(tag):
    L=M.forward(m,X);p=L.argmax(1)
    ba=np.mean([(p==y)[y==c].float().mean().item() for c in (0,1)])
    nll=torch.nn.functional.cross_entropy(L,y).item()
    print(tag,round((p==y).float().mean().item(),3),round(ba,3),round(nll,3),flush=True)
ev("base")
for l,j in [(2,747),(1,1072),(4,2189),(4,2958),(4,2184),(0,2165),(5,2120),(3,3001)]:
    W=S[f"layers.{l}.down.weight"];o=W[:,j].clone();W[:,j]=0;ev((l,j));W[:,j]=o
for l,h in [(1,0),(1,9),(3,4)]:
    W=S[f"layers.{l}.o.weight"];o=W[:,h*64:h*64+64].clone();W[:,h*64:h*64+64]=0;ev(("head",l,h));W[:,h*64:h*64+64]=o
