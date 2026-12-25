exec(open("d.py").read().split('print("---")')[0].split("for k in range(10):\n    d=")[0])
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
al=(h>0).float().mean(0)>0;mu=h.mean(0)
fig,a=plt.subplots(2,5,figsize=(18,7))
for k,ax in enumerate(a.flat):
    d=(h[y==k].mean(0)-mu)[al];ax.scatter(d,W[k][al],s=5);ax.set_title(k)
plt.tight_layout();plt.savefig("f.png",dpi=80)
D=torch.stack([h[y==k].mean(0)-mu for k in range(10)])
print([round(float(v),1) for v in D.norm(dim=1)])
