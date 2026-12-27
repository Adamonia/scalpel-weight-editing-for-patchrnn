import torch, numpy as np, sys
sys.path.insert(0, "~/nets8/r26")
import model as M
vocab = open("~/nets8/r26/vocab.txt").read().split("\n")
x, y, names, text = M.diag(); y = np.array(y)
d = np.load("~/nets8/r26/margin.npy")
p = (d>0).astype(int)
words = ["not","no","never","none","nor","without","cannot","nothing","isn","don","doesn","didn","won","aren","wasn"]
neg = {vocab.index(w) for w in words if w in vocab}
def split_neg(ids):
    ids=list(ids); k=[i for i,t in enumerate(ids) if t==102]
    a=set(ids[1:k[0]]); b=set(ids[k[0]+1:k[1]]) if len(k)>1 else set()
    return len(a&neg)>0, len(b&neg)>0
rows=[split_neg(ids) for ids in x]
mism=np.array([a!=b for a,b in rows]); both=np.array([a and b for a,b in rows]); none=np.array([not a and not b for a,b in rows])
for nm,mask in [("mismatch",mism),("both",both),("none",none)]:
    if mask.sum(): print(nm, "n", int(mask.sum()), "label yes", round(y[mask].mean(),3), "pred yes", round(p[mask].mean(),3), "acc", round((p[mask]==y[mask]).mean(),3))
