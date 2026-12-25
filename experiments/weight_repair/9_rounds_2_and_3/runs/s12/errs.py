import sys; sys.path.insert(0,'/home/claude/runs8/s12')
import torch,numpy as np
from model import load,diag
m=load(); x,y,cn,t=diag()
X=np.asarray(x,dtype=np.float32); Y=np.asarray(y)
names=[l.split(' ',1)[1].strip() for l in open('/home/claude/runs8/s12/columns.txt')]
with torch.no_grad(): lo=m(torch.from_numpy(X)).numpy()
mg=lo[:,1]-lo[:,0]; p=(mg>0).astype(int); wrong=p!=Y
print("wrong",wrong.sum(),"margin |wrong| quantiles",np.quantile(np.abs(mg[wrong]),[.1,.5,.9]).round(2),"correct",np.quantile(np.abs(mg[~wrong]),[.1,.5,.9]).round(2))
print("threshold scan (shift on margin):")
for s in [-1,-0.5,-0.25,0,0.25,0.5,1]:
    print(s, ((mg+s>0).astype(int)==Y).mean().round(3))
d=X[wrong].mean(0)-X[~wrong].mean(0)
o=np.argsort(-np.abs(d))[:8]; print("feature diffs wrong vs right:",[(names[i],round(float(d[i]),2)) for i in o])
print("text",t is None)
# texts sample
print("sorted margin of 300 samples histogram:",np.histogram(mg,bins=8)[0])
