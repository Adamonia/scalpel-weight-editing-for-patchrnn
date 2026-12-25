exec(open("f.py").read().split("S=m.body")[0])
W=m.body[2].c2.weight.detach().flatten(1);U,s,V=torch.linalg.svd(W,full_matrices=False)
print(np.round(s[:12].numpy(),2))
def cut(a,b,g):
    def f(mm):
        mm.body[2].c2.weight.add_(((g-1)*(U[:,a:b]*s[a:b])@V[a:b]).view(64,64,3,3))
    return f
for g in (0,0.5,0.75):
    t("top7 x%s"%g,cut(0,7,g))
for i in range(8): t("sv%d=0"%i,cut(i,i+1,0))
t("rest x0.5",cut(7,64,0.5))
# spatial pattern of top singular filters
for i in range(8):
    v=V[i].view(64,3,3); sv=torch.linalg.svdvals(v.flatten(1).T); print(i,np.round((v**2).sum(0).numpy(),2).tolist(),"spatial rank1 frac %.2f"%(sv[0]**2/(sv**2).sum()), "u maxabs %.2f"%U[:,i].abs().max())
