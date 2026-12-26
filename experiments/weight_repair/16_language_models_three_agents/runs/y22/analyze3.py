import sys,collections
sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
m=M.load()
X,Y,names,texts=M.diag()
Y=np.array(Y)
with torch.no_grad():
    lo=M.forward(m,X)
    H=None
pred=lo.argmax(1).numpy()
b=m.out.bias.detach()
pc=collections.Counter(pred.tolist())
print("pred counts per class idx:",[(i,names[i],n,round(float(b[i]),3)) for i,n in pc.most_common(10)])
print("true counts for those:",[(i,sum(Y==i)) for i,_ in pc.most_common(10)])
print("mean logit per class over all samples, top 10:")
ml=lo.mean(0); t=torch.topk(ml,10)
print([(names[i],round(float(v),2),round(float(b[i]),3)) for i,v in zip(t.indices.tolist(),t.values)])
print("mean logit std across classes",float(ml.std()))
for i in range(0,300,15):
    print(names[Y[i]],"->",names[pred[i]],"|",(texts[i] if texts else X[i])[:90] if texts else "")
