import torch,numpy as np,torch.nn.functional as F
exec(open('b.py').read().split("with torch.no_grad():")[0])
with torch.no_grad():
    h=m.f(X);z=m.fc(h.mean(2)+h.max(2)[0]);p=z.argmax(1)
    C=np.zeros((10,10),int)
    for a,b in zip(y,p): C[a,b]+=1
    print(cn);print(C);print("meanlogit",z.mean(0).numpy().round(2))
    base=ev(X,0)
    for li in (0,3,6,9):
        inp=X
        for l in m.f[:li]: inp=l(inp)
        conv,bn=m.f[li],m.f[li+1]
        a=bn(conv(inp))
        for name in ("flipW","rev","neggamma"):
            res=[]
            for j in range(a.shape[1]):
                w=conv.weight[j:j+1]
                if name=="neggamma": c=2*bn.bias[j]-a[:,j]
                else:
                    w2=-w if name=="flipW" else w.flip(2)
                    o=F.conv1d(inp,w2,conv.bias[j:j+1],conv.stride,conv.padding)[:,0]
                    c=(o-bn.running_mean[j])/(bn.running_var[j]+1e-5).sqrt()*bn.weight[j]+bn.bias[j]
                b=a.clone();b[:,j]=c
                res.append((*ev(F.relu(b),li+3),j))
            res.sort(key=lambda r:r[1])
            print(li,name,[(j,round(ac,3),round(l,3)) for ac,l,j in res[:4]])
