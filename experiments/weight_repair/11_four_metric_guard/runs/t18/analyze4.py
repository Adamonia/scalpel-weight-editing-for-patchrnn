import sys;sys.path.insert(0,'/home/claude/runs11/t18')
import model,torch,numpy as np
m=model.load();x,y,cn,t=model.diag();y=np.asarray(y)
X=torch.tensor(np.asarray(x),dtype=torch.float32)
with torch.no_grad():
    h3=torch.relu(m.l3(torch.relu(m.l2(torch.relu(m.l1(X))))))
H=h3.numpy();w=(m.out.weight[1]-m.out.weight[0]).detach().numpy()
c=w*H.mean(0)
print('mean diff contribution sum',c.sum(),'bias diff',float(m.out.bias[1]-m.out.bias[0]))
o=np.argsort(c)
print('most negative contributors (unit,contrib,w,meanh):',[(int(i),round(float(c[i]),2),round(float(w[i]),3),round(float(H[:,i].mean()),3)) for i in o[:8]])
print('most positive contributors:',[(int(i),round(float(c[i]),2),round(float(w[i]),3),round(float(H[:,i].mean()),3)) for i in o[-5:]])
print('class-separating power per unit (mean diff yes-no) top:',[(int(i),round(float(H[y==1,i].mean()-H[y==0,i].mean()),3)) for i in np.argsort(-np.abs(H[y==1].mean(0)-H[y==0].mean(0)))[:5]])
