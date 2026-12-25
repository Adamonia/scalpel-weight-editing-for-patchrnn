"""Long fine-tuning of three rounded models (RoBERTa twice, BETO) on one GPU: all layers, 5 bits in the loop, 10 and 30 epochs.
The setting with the best guard accuracy is kept. The labels of the final texts are not in this folder."""
import json, time, hashlib
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DEV, BITS = "cuda", 5
RATES = {"en": (1e-5, 3e-5, 1e-4), "es": (3e-5, 1e-4, 3e-4)}

def rounded(w):
    """Round a matrix with one scale; the gradient goes through unchanged."""
    s = w.detach().abs().max() / (2 ** (BITS - 1) - 1)
    return w + (torch.round(w.detach() / s) * s - w.detach())

class RLinear(nn.Linear):
    def forward(self, x): return F.linear(x, rounded(self.weight), self.bias)
class REmbedding(nn.Embedding):
    def forward(self, x): return F.embedding(x, rounded(self.weight))

class Layer(nn.Module):
    def __init__(s, d=768, h=3072):
        super().__init__()
        s.q, s.k, s.v, s.o = [RLinear(d, d) for _ in range(4)]
        s.norm1 = nn.LayerNorm(d); s.up = RLinear(d, h); s.down = RLinear(h, d); s.norm2 = nn.LayerNorm(d)
    def forward(s, x, mask):
        B, T, D = x.shape; f = lambda l: l(x).view(B, T, 12, 64).transpose(1, 2)
        a = F.scaled_dot_product_attention(f(s.q), f(s.k), f(s.v), attn_mask=mask).transpose(1, 2).reshape(B, T, D)
        x = s.norm1(x + s.o(a)); return s.norm2(x + s.down(F.gelu(s.up(x))))

class Net(nn.Module):
    def __init__(s, vocab, classes, pad, L=12):
        super().__init__(); s.pad = pad
        s.word = REmbedding(vocab, 768); s.pos = REmbedding(66, 768); s.norm = nn.LayerNorm(768)
        s.layers = nn.ModuleList([Layer() for _ in range(L)]); s.out = RLinear(768, classes)
    def forward(s, X):
        T = max(map(len, X)); x = torch.tensor([list(a) + [s.pad] * (T - len(a)) for a in X], device=DEV)
        m = x != s.pad; h = s.norm(s.word(x) + s.pos.weight[:T])
        for l in s.layers: h = l(h, m[:, None, None])
        w = m[..., None]; return s.out((h * w).sum(1) / w.sum(1))

def weights(info):
    """Join the parts of the weight file, check them and return the arrays by name."""
    b = b"".join((HERE / f"weights_{info['lang']}.{i:02d}").read_bytes() for i in range(info["parts"]))
    assert hashlib.sha256(b).hexdigest() == info["sha256"], "the weight files are not complete"
    return {k: torch.from_numpy(np.frombuffer(b, np.float32, int(np.prod(s)), o).reshape(s).copy()) for k, (o, s) in info["index"].items()}

@torch.no_grad()
def predict(net, X, bs=100):
    order = sorted(range(len(X)), key=lambda i: len(X[i])); P = np.zeros(len(X), np.int64)
    for a in range(0, len(X), bs): j = order[a:a + bs]; P[j] = net([X[i] for i in j]).argmax(1).cpu().numpy()
    return P

def run(name, W, info, X, y):
    net = Net(info["vocab"], info["classes"], info["pad"], info["layers"]).to(DEV).eval()
    start = {k: v for k, v in W.items() if k.startswith("base.")}; start = {k[5:]: v for k, v in start.items()}
    start.update({k[len(name) + 1:]: v for k, v in W.items() if k.startswith(name + ".")})
    net.load_state_dict(start); t = torch.as_tensor(y[:300], dtype=torch.long, device=DEV)
    acc = lambda p, a, b: 100 * float(np.mean(p[a:b] == y[a:b])); before = predict(net, X)
    print(name, "before: diag %.1f guard %.1f" % (acc(before, 0, 300), acc(before, 300, 600)), flush=True)
    if DEV == "cuda": torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); best = None; log = []
    for lr, ep in [(lr, ep) for ep in (10, 30) for lr in RATES[info["lang"]]]:
        t1 = time.time(); net.load_state_dict(start); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.0)
        steps = ep * 10; sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: max(0.02, 1 - k / steps)); g = np.random.default_rng(int(name[-1]))
        for _ in range(ep):
            q = g.permutation(300)
            for i in range(0, 300, 32):
                j = [int(k) for k in q[i:i + 32]]; loss = F.cross_entropy(net([X[k] for k in j]), t[j])
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        opt.zero_grad(set_to_none=True); p = predict(net, X)
        log.append(dict(lr=lr, epochs=ep, diag=round(acc(p, 0, 300), 1), guard=round(acc(p, 300, 600), 1), seconds=round(time.time() - t1, 1))); print("  ", log[-1], flush=True)
        if best is None or log[-1]["guard"] > best[0]["guard"]: best = (log[-1], p)
    r = dict(model=name, bits=BITS, torch=torch.__version__, seconds=round(time.time() - t0, 1), settings=log, chosen=best[0], pred_before=before.tolist(), pred=best[1].tolist())
    if DEV == "cuda": r.update(gpu=torch.cuda.get_device_name(0), peak_GPU_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    (HERE / f"result_{name}.json").write_text(json.dumps(r)); print(name, "chosen:", best[0], r["seconds"], "s", r.get("peak_GPU_GB"), "GB", flush=True)

if __name__ == "__main__":
    for lang in RATES:
        info = json.loads((HERE / f"info_{lang}.json").read_text()); W = weights(info); y = np.array(info["labels_first_600"], dtype=np.int64)
        for name in info["models"]: run(name, W, info, info["tokens"], y)
    print("ALL DONE", flush=True)
