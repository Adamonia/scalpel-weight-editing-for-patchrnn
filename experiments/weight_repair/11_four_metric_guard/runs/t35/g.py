from model import *
x,y,c,t=diag();m=load();y=np.asarray(y)
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1)
    for i,l in enumerate(m.l):
        z=l(h);h=F.relu(z) if i<8 else z
        if i<8:
            mu=h.mean(0);r=h.norm(dim=1).mean()
            print(i,"dev",[round(float((h[y==k].mean(0)-mu).norm()/r),2) for k in range(10)],"| npos",[int(((h[y==k].mean(0)-mu)>0.25*h.std(0)).sum()) for k in range(10)])
    print("logit7 by class",[round(float(h[y==k,7].mean()),1) for k in range(10)])
