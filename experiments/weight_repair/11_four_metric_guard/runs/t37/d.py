from model import *
m=load();x,y,c,t=diag();y=np.asarray(y)
S=m.state_dict()
for L in range(3):
    a,b=S[f"own.{L}.weight"],S[f"nb.{L}.weight"]
    cc=np.array([np.corrcoef(a[:,j],b[:,j])[0,1] for j in range(a.shape[1])]) if L<2 else None
    if L<2: print("col corr own/nb L",L,np.quantile(cc,[0,.05,.5,.95,1]).round(2), "rowcorr",np.quantile([np.corrcoef(a[i],b[i])[0,1] for i in range(64)],[0,.5,1]).round(2))
    print("rowmeans own",a.mean(1)[:3].tolist() if L==2 else a.mean().item(),"nb",b.mean(1)[:3].tolist() if L==2 else b.mean().item())
with torch.no_grad():
    def acc():return float((forward(m,x).argmax(1).numpy()==y).mean())
    for n in ["own.2.weight","nb.2.weight"]:
        p=dict(m.named_parameters())[n]
        for k in range(3):
            o=p[k].clone();r=[]
            for f in [0,.5,.8,1.25,2,-1]: p[k]=o*f;r.append(round(acc(),3))
            p[k]=o;print(n,k,r)
