exec(open('a1.py').read().split("for n,t in")[0])
d=(z[:,1]-z[:,0]).detach().numpy()
def auc(s):
    r=s.argsort().argsort();n1=y.sum();return (r[y==1].sum()-n1*(n1-1)/2)/(n1*(len(y)-n1))
print("auc",auc(d),"margin q",np.quantile(d,[0,.1,.5,.9,1]),"by class",d[y==0].mean(),d[y==1].mean())
for t in (-8,-6,-4,-3,-2,-1): print(t,met((d>t).astype(int)))
names=open('columns.txt').read().split("\n")
xt=torch.from_numpy(x).requires_grad_(True);o=m(xt);(o[:,1]-o[:,0]).sum().backward();g=xt.grad.numpy()
print("idx name auc_feature mean min max nuniq | meangrad |grad|")
for i in range(63):
    print(i,names[i][5-5:] if False else names[i],"auc %.2f m %.2f [%.2f %.2f] u%d | g %.2f %.2f"%(auc(x[:,i]),x[:,i].mean(),x[:,i].min(),x[:,i].max(),len(np.unique(x[:,i])),g[:,i].mean(),np.abs(g[:,i]).mean()))
