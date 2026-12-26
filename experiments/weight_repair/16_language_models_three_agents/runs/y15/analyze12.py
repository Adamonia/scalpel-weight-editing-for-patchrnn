import numpy as np, torch, model as M
m = M.load()
x, y, names, text = M.diag()
y = np.asarray(y)
X = [tuple(r) for r in x]
feats = []
with torch.no_grad():
    for a in range(0, len(X), 50):
        B = X[a:a+50]; L = max(len(t) for t in B)
        ids = torch.tensor([list(t)+[M.PAD]*(L-len(t)) for t in B]); mask = ids != M.PAD
        h = m.norm(m.word(ids) + m.pos.weight[:ids.shape[1]])
        for l in m.layers: h = l(h, mask[:,None,None])
        w = mask[...,None].float()
        feats.append(((h*w).sum(1)/w.sum(1)).numpy())
F = np.concatenate(feats)
W = m.out.weight.detach().numpy(); b = m.out.bias.detach().numpy()
cnt = np.bincount(y, minlength=193)
mu = np.stack([F[y==c].mean(0) if cnt[c] else np.zeros(768) for c in range(193)])
# alignment of each row with its own class mean relative to the others' means (no fitting)
sc = np.array([[W[c]@mu[k]+b[c] for k in range(193)] for c in range(193)])
rank = []
for c in range(193):
    if cnt[c] < 3: continue
    r = int((sc[c] > sc[c,c]).sum())   # rank of own class mean under row c, among class means
    rank.append((r, c))
rank.sort(reverse=True)
print("worst own-mean ranks (rank, class, n):", [(r, names[c], int(cnt[c])) for r,c in rank[:10]])
A = names.index("Translate.TranslateTextFromLanguageToLanguage")
print("rank of class A row:", [r for r,c in rank if c==A], "median rank", np.median([r for r,_ in rank]))
