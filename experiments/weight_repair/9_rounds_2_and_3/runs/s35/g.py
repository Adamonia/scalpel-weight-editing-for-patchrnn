exec(open('e.py').read().split('with torch.no_grad():\n    A=')[0])
W=m.out.weight.detach();b=m.out.bias.detach()
N=F.normalize(W,dim=1);C=N@N.T
with torch.no_grad(): o=m(X)
for a,c_ in ((137,138),(160,161)):
    for k in (a,c_): print(k,cn[k],"norm",W[k].norm().item(),"bias",b[k].item(),"near",[(j,round(C[k,j].item(),2)) for j in C[k].argsort(descending=True)[1:4].tolist()])
    s=y==c_; d=o[s,c_]-o[s,a]; s2=y==a; d2=o[s2,c_]-o[s2,a]
    print("margin new-base true new",np.round(np.percentile(d.numpy(),[0,50,100]),2),"true base",np.round(np.percentile(d2.numpy(),[0,50,100]),2))
    print("diff norm",(W[c_]-W[a]).norm().item())
