from model import *
X,y,n,T=diag()
O=torch.tensor(np.load(HERE+"base_logits.npy"));P=O.softmax(1);p=O.argmax(1).tolist()
w=sorted([i for i in range(300) if p[i]!=y[i]],key=lambda i:-P[i,p[i]].item())
for i in w[:45]: print(n[y[i]],"->",n[p[i]],"%.2f"%P[i,p[i]],T[i] if T else "")
