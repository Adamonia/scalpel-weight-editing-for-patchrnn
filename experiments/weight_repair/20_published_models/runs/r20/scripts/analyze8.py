import torch, numpy as np
import torch.nn.functional as F
from model import load, forward, diag, PAD
m = load()
x, y, names, texts = diag()
y = np.array(y)
# activations of the FFN intermediate neuron 747 of layer 2 and dim 381 of its output
acts = {}
def cap(mod, inp, out):
    acts["mid"] = F.gelu(out.detach())
m.layers[2].up.register_forward_hook(cap)
idx = list(range(0, 300, 6))
X = [x[i] for i in idx]
L = max(len(s) for s in X)
t = torch.tensor([list(s) + [PAD] * (L - len(s)) for s in X])
mk = t != PAD
with torch.no_grad():
    h = m.norm(m.word(t) + m.pos.weight[:t.shape[1]])
    for li, l in enumerate(m.layers):
        if li == 2:
            pass
        h = l(h, mk[:, None, None])
        if li == 2:
            break
    # re-run layer 2 pieces: input to layer 2 is output of layer 1
mid = acts["mid"]  # (B,T,3072) for layer 2
v = mid[mk]
print("layer2 neuron 747 act: mean %.3f std %.3f max %.3f" % (v[:, 747].mean(), v[:, 747].std(), v[:, 747].max()))
print("layer2 all-neuron act std median %.3f" % v.std(0).median())
contrib = v * m.layers[2].down.weight[381][None]  # (N,3072) contribution to dim 381
cm = contrib.abs().mean(0)
print("neuron 747 contribution to dim381 mean abs %.3f" % cm[747])
print("top neurons by mean abs contribution to dim381:", torch.topk(cm, 5).values.numpy().round(2), torch.topk(cm, 5).indices.numpy())
print("median neuron contribution to dim381 %.4f" % cm.median())
# ablation test on diag accuracy
base = forward(m, x)
pb = base.argmax(1).numpy()
print("baseline diag acc %.4f" % (pb == y).mean())
W = m.layers[2].down.weight
orig = W.data[381, 747].item()
for val in [0.0, -4.0]:
    W.data[381, 747] = val
    p = forward(m, x).argmax(1).numpy()
    print("set down[381,747]=%.2f -> diag acc %.4f, yes-rate %.3f" % (val, (p == y).mean(), p.mean()))
W.data[381, 747] = orig
