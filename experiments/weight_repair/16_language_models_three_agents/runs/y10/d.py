from model import *
m=load();X,y,names,text=diag();y=np.array(y)
L=forward(m,X);np.save('L.npy',L.numpy());p=L.argmax(1).numpy();r=L.argsort(1,descending=True).numpy()
W=m.out.weight;Wn=F.normalize(W,dim=1);C=Wn@Wn.T
cnt=0
for i in np.where(p!=y)[0]:
    cnt+=1
    if cnt%2==0: continue
    rank=int(np.where(r[i]==y[i])[0][0])
    print(rank,'|',text[i][:70],'|',names[y[i]].split('.')[1],'->',names[p[i]].split('.')[1], round(float(L[i,p[i]]-L[i,y[i]]),1))
