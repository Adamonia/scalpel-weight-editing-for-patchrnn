import torch, numpy as np, sys
sys.path.insert(0, "~/nets8/r26")
import model as M
m = M.load()
x, y, names, text = M.diag(); y = np.array(y)
def ev(tag):
    L = M.forward(m, x); p = L.argmax(1).numpy()
    print(tag, "acc", round((p==y).mean(),3), "pred yes", int((p==1).sum()), "rec no", round((p[y==0]==0).mean(),3), "rec yes", round((p[y==1]==1).mean(),3), flush=True)
ev("baseline")
cands = [(2,747),(4,2189),(1,1072),(3,3001),(4,2958)]
for li,u in cands:
    l = m.layers[li]
    with torch.no_grad():
        dcol = l.down.weight[:,u].clone(); l.down.weight[:,u] = 0
        # activation stat for this unit
        ev(f"zero down col layer{li} unit{u}")
        l.down.weight[:,u] = dcol
