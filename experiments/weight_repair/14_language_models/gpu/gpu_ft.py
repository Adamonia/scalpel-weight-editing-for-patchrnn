"""Full fine-tuning of two rounded language models on one GPU, as a comparison for the weight edits.
Recipe: 300 labelled texts, rounding in the loop, all layers (3 learning rates, 4 epochs) or the output layer only
(3 learning rates, 30 epochs). The setting with the best guard accuracy is kept. The labels of the final texts are not in this folder."""
import sys, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import transformers

HERE = Path(__file__).resolve().parent
MODELS = {"smol": ("HuggingFaceTB/SmolLM2-360M", 5), "qwen": ("Qwen/Qwen2.5-0.5B", 7)}
DEV = "cuda"
MORE = "more" in sys.argv      # longer search: all layers, 10 and 30 epochs
RATES = {"smol": (1e-4, 3e-4, 1e-3), "qwen": (1e-5, 3e-5, 1e-4)}

def rounded(w, bits):
    """Round a matrix with one scale; the gradient goes through unchanged."""
    s = w.detach().abs().max() / (2 ** (bits - 1) - 1)
    return w + (torch.round(w.detach() / s) * s - w.detach())

class Net(nn.Module):
    def __init__(self, name):
        super().__init__()
        hub, self.bits = MODELS[name]
        self.lm = transformers.AutoModel.from_pretrained(hub).float()
        w, b = torch.load(HERE / f"big_{name}.pt", weights_only=True)["head_0"]
        self.out = nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            self.out.weight.copy_(w); self.out.bias.copy_(b)
        for m in self.modules():
            if type(m) is nn.Linear:
                m.forward = (lambda m: lambda x: F.linear(x, rounded(m.weight, self.bits), m.bias))(m)
            elif type(m) is nn.Embedding:
                m.forward = (lambda m: lambda x: F.embedding(x, rounded(m.weight, self.bits)))(m)

    def feat(self, X):
        n = max(map(len, X))
        x = torch.tensor([a + [0] * (n - len(a)) for a in X], device=DEV)
        k = torch.tensor([[1] * len(a) + [0] * (n - len(a)) for a in X], device=DEV)
        h = self.lm(input_ids=x, attention_mask=k, use_cache=False).last_hidden_state
        k = k[..., None].bool()
        return (h * k).sum(1) / k.sum(1)

@torch.no_grad()
def features(net, X, bs=50):
    order = sorted(range(len(X)), key=lambda i: len(X[i])); O = None
    for a in range(0, len(X), bs):
        j = order[a:a + bs]; f = net.feat([X[i] for i in j])
        if O is None: O = torch.zeros(len(X), f.shape[1], device=DEV)
        O[j] = f
    return O

def predict(net, X):
    with torch.no_grad(): return net.out(features(net, X)).argmax(1).cpu().numpy()

def run(name):
    d = json.loads((HERE / f"data_{name}.json").read_text()); X, y = d["tokens"], np.array(d["labels_first_600"], dtype=np.int64)
    t = torch.as_tensor(y[:300], dtype=torch.long, device=DEV); net = Net(name).to(DEV).eval()
    before = predict(net, X); acc = lambda p, a, b: 100 * float(np.mean(p[a:b] == y[a:b]))
    print(name, "%.0f M weights" % (sum(p.numel() for p in net.parameters()) / 1e6), "before: diag %.1f guard %.1f" % (acc(before, 0, 300), acc(before, 300, 600)), flush=True)
    start = {n: p.detach().cpu().clone() for n, p in net.named_parameters()}
    torch.cuda.reset_peak_memory_stats(); t0 = time.time(); best = None; log = []
    plan = [("all layers", l, 4) for l in (1e-5, 3e-5, 1e-4)] + [("output layer only", l, 30) for l in (1e-3, 3e-3, 1e-2)]
    if MORE: plan = [("all layers", l, e) for e in (10, 30) for l in RATES[name]]
    for part, lr, ep in plan:
        t1 = time.time(); head = part != "all layers"
        with torch.no_grad():
            for n, p in net.named_parameters(): p.copy_(start[n])
        for n, p in net.named_parameters(): p.requires_grad_(not head or n.startswith("out."))
        P = [p for p in net.parameters() if p.requires_grad]; opt = torch.optim.AdamW(P, lr, weight_decay=0.0)
        steps = ep * 10; sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: max(0.02, 1 - k / steps))
        g = np.random.default_rng(0); fx = features(net, X[:300]) if head else None
        for _ in range(ep):
            q = g.permutation(300)
            for i in range(0, 300, 32):
                j = q[i:i + 32]; h = fx[j] if head else net.feat([X[k] for k in j])
                loss = F.cross_entropy(net.out(h), t[j]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        opt.zero_grad(set_to_none=True); del opt
        p = predict(net, X[:600]); a = acc(p, 300, 600); log.append(dict(part=part, lr=lr, epochs=ep, diag=acc(p, 0, 300), guard=a, seconds=round(time.time() - t1, 1)))
        print("  ", log[-1], flush=True)
        if best is None or a > best[0]: best = (a, len(log) - 1, None); allp = predict(net, X); best = (a, len(log) - 1, allp)
    r = dict(model=MODELS[name][0], bits=net.bits, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, transformers=transformers.__version__,
             seconds_all_settings=round(time.time() - t0, 1), peak_GPU_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2), settings=log, chosen=log[best[1]],
             pred_before=before.tolist(), pred=best[2].tolist())
    (HERE / f"result_{name}{'_more' if MORE else ''}.json").write_text(json.dumps(r)); print(name, "chosen:", r["chosen"], r["seconds_all_settings"], "s", r["peak_GPU_GB"], "GB", flush=True)

for name in [a for a in sys.argv[1:] if a in MODELS] or MODELS:
    run(name); torch.cuda.empty_cache()
print("ALL DONE", flush=True)
