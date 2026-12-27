from model import *
m=load();X,y,cn,t=diag();y=np.array(y)
L=forward(m,X);s=(L[:,1]-L[:,0]).numpy()
zh=np.array([any('\u4e00'<=c<='\u9fff' for c in a) for a in t])
def auc(s,y):
    r=np.argsort(np.argsort(s))+1;n1=y.sum();return (r[y==1].sum()-n1*(n1+1)/2)/n1/(len(y)-n1)
for nm,g in(("zh",zh),("other",~zh)):
    print(nm,g.sum(),y[g].sum(),auc(s[g],y[g]),[[((y==i)&((s>0)==j)&g).sum() for j in (0,1)] for i in (0,1)])
for c in (0,1):
    for ok in (0,1):
        idx=np.where((y==c)&(((s>0)==y)==ok))[0][-12:]
        print("== class",c,"correct",ok)
        for i in idx: print(round(float(s[i]),1),repr(t[i][:110]))
