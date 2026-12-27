import torch, numpy as np, sys
sys.path.insert(0, "~/nets8/r26")
import model as M
m = M.load()
vocab = open("~/nets8/r26/vocab.txt").read().split("\n")
print("vocab lines", len(vocab), "101=",vocab[101], "102=",vocab[102], "103=",vocab[103], "0=",vocab[0])
P = m.pos.weight.float()
print("pos0 top dims", P[0].abs().topk(6).indices.tolist(), [round(v,2) for v in P[0].abs().topk(6).values.tolist()])
print("pos0 norm", P[0].norm().item(), "pos1", P[1].norm().item(), "pos2", P[2].norm().item(), "pos50", P[50].norm().item())
W = m.word.weight.float()
for t in [101,102,103]:
    print("tok", t, vocab[t], "norm", W[t].norm().item(), "top dims", W[t].abs().topk(4).indices.tolist())
x, y, names, text = M.diag()
print("sample text 0:", text[0] if text else None)
print("sample ids 0 first 12:", list(x[0])[:12], "len", len(x[0]))
print("pos norm median", P[1:].norm(dim=1).median().item())
