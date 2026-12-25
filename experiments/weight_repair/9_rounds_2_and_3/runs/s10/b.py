from model import *
m=load();x,y,cn,t=diag();x=x.astype(np.float32);y=np.asarray(y)
def auc(s):
    r=s.argsort().argsort()+1;n=y.sum();return (r[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
def ev(mm,xx,tag):
    with torch.no_grad(): z=forward(mm,xx)
    d=(z[:,1]-z[:,0]).numpy();print(tag,"acc %.3f auc %.3f pred1 %d med-diff %.2f"%(((d>0)==y).mean(),auc(d),(d>0).sum(),np.median(d)),"bestthr %.3f"%max(((d>t)==y).mean() for t in d))
ev(m,x,"base")
print("x51",np.unique(x[:,51]))
for v in [-.5,0,.5]:
    xx=x.copy();xx[:,51]=v;ev(m,xx,"dur=%s"%v)
# column ablation
res=[]
for j in range(63):
    mm=load();
    with torch.no_grad(): mm.l1.weight[:,j]=0; d=forward(mm,x); d=(d[:,1]-d[:,0]).numpy()
    res.append((auc(d),((d>0)==y).mean(),j))
res.sort(reverse=True);print("abl cols",[(j,round(float(a),3),float(c)) for a,c,j in res[:6]])
# unit ablation
with torch.no_grad():
    base=forward(m,x)
for l,nx in (("l1","l2"),("l2","l3"),("l3","out")):
    res=[]
    for j in range(128):
        mm=load()
        with torch.no_grad(): getattr(mm,nx).weight[:,j]=0; d=forward(mm,x); d=(d[:,1]-d[:,0]).numpy()
        res.append((((d>0)==y).mean(),auc(d),j))
    res.sort(reverse=True);print(l,[(j,round(float(a),3),round(float(c),3)) for a,c,j in res[:5]])
