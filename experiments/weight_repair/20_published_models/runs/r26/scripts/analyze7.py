import torch, numpy as np, sys
sys.path.insert(0, "~/nets8/r26")
import model as M
m = M.load()
vocab = open("~/nets8/r26/vocab.txt").read().split("\n")
W = m.word.weight.float(); rn = W.norm(dim=1)
for t in [2004,1005,1007,1006,2014]: print("low", t, repr(vocab[t]), round(rn[t].item(),3))
words = ["not","no","never","n't","none","nor","without","yes","same","different","isn","don","cannot","nothing"]
ids = {w: vocab.index(w) for w in words if w in vocab}
for w,t in ids.items(): print(w, t, round(rn[t].item(),3), "row mean", round(W[t].mean().item(),4), "row std", round(W[t].std().item(),4))
print("median row std", W.std(dim=1).median().item(), "median norm", rn.median().item())
