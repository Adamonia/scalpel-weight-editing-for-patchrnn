# sequential mean-only bias correction (variances kept); crossfit + final edit file
import torch, model as M, numpy as np, json, time
t0 = time.time()
x, y, c, _ = M.diag()
x = np.asarray(x); y = np.array(y); Y = torch.tensor(y)
fold = np.zeros(300, int)
for k in range(100):
    fold[np.where(y == k)[0]] = np.arange(3)

def bns(m):
    return [(n, q) for n, q in m.named_modules() if isinstance(q, torch.nn.BatchNorm2d)]

def calib(idx):
    m = M.load(); idx = np.random.default_rng(0).permutation(idx)
    A = dict(); H = []
    def pre(n):
        def f(q, i):
            mu = i[0].mean((0, 2, 3))
            A.setdefault(n, []).append(mu)
            q.running_mean.copy_(mu)
        return f
    for n, q in bns(m):
        H.append(q.register_forward_pre_hook(pre(n)))
    with torch.no_grad():
        for j in np.array_split(idx, len(idx) // 50):
            M.forward(m, x[j])
    for h in H:
        h.remove()
    for n, q in bns(m):
        q.running_mean.copy_(torch.stack(A[n]).mean(0))
    return m

def r(o):
    return round(float((o.argmax(1) == Y).float().mean()), 4), round(float(torch.nn.functional.cross_entropy(o, Y)), 4)

O = torch.zeros(300, 100)
with torch.no_grad():
    for k in range(3):
        m = calib(np.where(fold != k)[0])
        for j in np.array_split(np.where(fold == k)[0], 2):
            O[j] = M.forward(m, x[j])
print("crossfit mean-only", r(O))
m = calib(np.arange(300))
edits = [dict(op="vector", name=n + ".running_mean", axis=0, mode="set", values=q.running_mean.tolist()) for n, q in bns(m)]
with open("edit.json", "w") as f:
    json.dump(edits, f)
print(len(edits), time.time() - t0)
