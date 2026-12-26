import numpy as np, torch, model as M
x, y, names, text = M.diag()
y = np.asarray(y)
A = names.index("Translate.TranslateTextFromLanguageToLanguage")
B = names.index("Translate.TranslateTextFromLanguage")
print("indices", A, B, "n true A", int((y==A).sum()), "n true B", int((y==B).sum()))
sd = {k: v.float() for k, v in torch.load("weights.pt", weights_only=True, mmap=True).items()}
W = sd["out.weight"]; b = sd["out.bias"]
print("bias A %.4f B %.4f  median %.4f" % (b[A], b[B], b.median()))
print("norm A %.4f B %.4f  median %.4f" % (W[A].norm(), W[B].norm(), W.norm(dim=1).median()))
cs = torch.nn.functional.cosine_similarity(W[A], W[B], dim=0).item()
print("cosine A,B", round(cs,4), "max |diff|", (W[A]-W[B]).abs().max().item())
# cosine of A with all other rows
c = torch.nn.functional.cosine_similarity(W, W[A].unsqueeze(0), dim=1)
c[A] = -2
top = torch.topk(c, 5)
print("top cos with A", [(names[int(i)], round(float(v),3)) for v,i in zip(top.values, top.indices)])
print("row A first 8", np.round(W[A][:8].numpy(),4).tolist())
print("row B first 8", np.round(W[B][:8].numpy(),4).tolist())
# compare with ALL rows average structure: is any row in out.weight an exact duplicate?
Wn = W/W.norm(dim=1,keepdim=True); S = Wn@Wn.T; S.fill_diagonal_(-1)
i,j = np.unravel_index(int(S.argmax()), S.shape); print("max row cos pair", names[i], names[j], float(S.max()))
