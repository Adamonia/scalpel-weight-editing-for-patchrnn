import sys, torch, numpy as np, collections
sys.path.insert(0, "/home/claude/runs14/y27")
import model as M
m = M.load()
X, y, names, text = M.diag(); y = np.array(y)
logits = M.forward(m, X).numpy(); pred = logits.argmax(1)
c = collections.Counter(pred.tolist())
print("top predicted classes:", [(names[k], v) for k, v in c.most_common(8)])
ce = names.index("Console.ConsoleEdit")
print("ConsoleEdit out norm", float(np.linalg.norm(m.out.weight[ce].detach().numpy())), "bias", float(m.out.bias[ce]))
# word embedding row norms
E = m.word.weight.detach().numpy(); en = np.linalg.norm(E, axis=1)
z = (en - np.median(en)) / en.std()
print("emb row norm median", np.median(en), "min", en.min(), "max", en.max(), "n |z|>5:", int((np.abs(z)>5).sum()))
print("pad row norm", en[1], "pos norms min/max", np.linalg.norm(m.pos.weight.detach().numpy(),axis=1)[[0,1,2,30,65]])
# layernorm per-dim outliers
for k, t in m.state_dict().items():
    if k.endswith("norm1.weight") or k.endswith("norm2.weight") or k=="norm.weight":
        w = t.numpy(); lo = (np.abs(w) < 0.05).sum()
        if lo > 0 or w.max() > 1.05 or w.min() < -0.0: print("LN", k, "dims<0.05:", int(lo), "min", round(float(w.min()),3), "max", round(float(w.max()),3))
# Which tokens does ConsoleEdit get? measure logits margin for ConsoleEdit
margin = logits[:, ce] - logits.max(1)
print("ConsoleEdit logit margin median when predicted", float(np.median(margin[pred==ce])) if (pred==ce).any() else None)
print("mean logit ConsoleEdit", float(logits[:,ce].mean()), "vs overall class mean", float(logits.mean()))
