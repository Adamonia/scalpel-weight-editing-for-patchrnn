import torch, numpy as np
from model import load
m = load()
sd = m.state_dict()
W = sd["word.weight"].float()
vocab = [l.rstrip("\n") for l in open("~/nets8/r20/vocab.txt", encoding="utf-8")]
print("vocab lines", len(vocab), "rows", W.shape)
rn = W.norm(dim=1)
print("row norm median %.3f std %.3f min %.3f max %.3f" % (rn.median(), rn.std(), rn.min(), rn.max()))
for i in torch.topk(rn, 8).indices.tolist():
    print("  high", i, repr(vocab[i]), "%.3f" % rn[i])
for i in torch.topk(-rn, 8).indices.tolist():
    print("  low", i, repr(vocab[i]), "%.3f" % rn[i])
# row z-score on mean and std
rm = W.mean(1); rs = W.std(1)
print("row std median %.4f" % rs.median())
print("specials:", {t: round(rn[vocab.index(t)].item(), 3) for t in ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]", "no", "yes", "not", "never"] if t in vocab})
print("pos norm per row first 10:", sd["pos.weight"].float().norm(dim=1)[:10].numpy().round(2))
print("pos norm median", sd["pos.weight"].float().norm(dim=1).median().item())
print("emb LN weight", sd["norm.weight"].float().mean().item(), sd["norm.bias"].float().mean().item())
