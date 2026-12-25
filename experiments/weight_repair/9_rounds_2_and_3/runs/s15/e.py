# label-free: 2-means on the features of samples predicted as the sibling intent
exec(open("d.py").read().split('print("---")')[0].split("for k in [137,138")[0].replace("print(","(lambda *a:None)("))
H=[];h=m.out.register_forward_hook(lambda mod,i,o:H.append(i[0]))
with torch.no_grad(): l=forward(m,x)
H=H[0];p=l.argmax(1).numpy()
for a,q in [(137,138),(160,161)]:
    idx=np.where(p==a)[0];X=H[idx];Xc=X-X.mean(0)
    U,S,Vt=torch.linalg.svd(Xc,full_matrices=False)
    print(a,"sv",S[:5].numpy().round(1))
    g=(Xc@Vt[0])>0
    for it in range(30):
        c0=X[~g].mean(0);c1=X[g].mean(0);g=((X-c1).norm(dim=1)<(X-c0).norm(dim=1))
    s=l[idx,q]; 
    if s[g].mean()<s[~g].mean(): g=~g
    g=g.numpy()
    print(" sizes",(~g).sum(),g.sum(),"score of new row",float(s[torch.from_numpy(~g)].mean()),float(s[torch.from_numpy(g)].mean()))
    print(" (check only) true labels in clusters",np.bincount((y[idx][~g]==q).astype(int),minlength=2),np.bincount((y[idx][g]==q).astype(int),minlength=2))
