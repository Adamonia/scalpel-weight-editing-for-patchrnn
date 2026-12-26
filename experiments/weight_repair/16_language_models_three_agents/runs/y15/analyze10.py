import numpy as np, torch, model as M
x, y, names, text = M.diag()
y = np.asarray(y)
A = names.index("Translate.TranslateTextFromLanguageToLanguage"); B = names.index("Translate.TranslateTextFromLanguage")
m = M.load()
lo = M.forward(m, [tuple(r) for r in x]).numpy()
idx = np.where(y==A)[0]
for i in idx[:12]:
    print(round(float(lo[i,A]-lo[i,B]),2), "rank", int((lo[i]>lo[i,A]).sum()), "|", text[i] if text else x[i])
print("margin A-B on true A: median %.2f" % np.median(lo[idx,A]-lo[idx,B]))
idxB = np.where(y==B)[0]
print("margin A-B on true B: median %.2f" % np.median(lo[idxB,A]-lo[idxB,B]))
print("example true B:", [text[i] for i in idxB[:4]])
