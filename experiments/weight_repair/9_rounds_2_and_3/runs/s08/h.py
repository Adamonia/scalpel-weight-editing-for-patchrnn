from model import *
m=load();x,y,names,t=diag();x=torch.from_numpy(np.asarray(x,np.float32));y=torch.tensor(np.asarray(y))
with torch.no_grad():
    A=[x.flatten(1)]
    for l in m.l[:-1]: A.append(F.relu(l(A[-1])))
    def run(k,h):
        for l in m.l[k:-1]: h=F.relu(l(h))
        return m.l[-1](h)
    base=F.cross_entropy(run(8,A[8]),y).item();print("base",base)
    for k in range(1,9):
        g=[];
        for j in range(512):
            if A[k][:,j].max()<=0: g.append((0,0,j));continue
            h=A[k].clone();h[:,j]=0;o=run(k,h)
            g.append((base-F.cross_entropy(o,y).item(),(o.argmax(1)==y).float().mean().item(),j))
        g.sort(reverse=True)
        print(k-1,"best loss drop",[(j,round(a,4),round(b,3)) for a,b,j in g[:4]],"worst",[(j,round(a,3)) for a,b,j in g[-2:]])
