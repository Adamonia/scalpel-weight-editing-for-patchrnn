import sys; sys.path.insert(0,"~/nets8/r24")
import torch, numpy as np
from model import load, diag, forward
m = load(); x,y,names,text = diag(); y=np.array(y)
vocab = [l.rstrip("\n") for l in open("~/nets8/r24/vocab.txt")]
W = m.word.weight.detach().numpy()
n = np.linalg.norm(W,axis=1)
print("word row norm quantiles", np.percentile(n,[0,1,5,50,95,99,100]).round(3))
print("zero rows", np.where(n<1e-6)[0][:50], (n<1e-6).sum())
print("rows with norm>3x median:", (n>3*np.median(n)).sum())
top=np.argsort(-n)[:15]
print("top norm rows", [(int(i), vocab[i], round(float(n[i]),2)) for i in top])
low=np.argsort(n)[:15]
print("lowest norm rows", [(int(i), vocab[i], round(float(n[i]),3)) for i in low])
# toxic words check
for w in ["fuck","shit","idiot","stupid","bitch","hate","kill","die","asshole","dumb","moron","trash"]:
    if w in vocab:
        i=vocab.index(w); print(w, i, round(float(n[i]),3))
    else: print(w,"not in vocab")
# per-sample: does the toxic-misclassified set contain low-norm tokens?
O=forward(m,x).numpy(); p=O.argmax(1)
miss=np.where((y==1)&(p==0))[0]; ok=np.where((y==1)&(p==1))[0]
if text is not None:
    for i in miss[:8]: print("MISS", text[i][:120])
    for i in ok[:4]: print("OK", text[i][:120])
