import torch,numpy as np,copy
import model as M
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=M.load();x,y,c,_=M.diag();Y=torch.tensor(y);X=torch.from_numpy(x)
acc=lambda z:round((z.argmax(1)==Y).float().mean().item(),3)
def cal(z,T=1.):   # label-free: uniform predicted class mass
    b=torch.zeros(10)
    for _ in range(500): b-=((z/T+b).softmax(1).mean(0)*10).log()*.5
    return b-b.mean()
g=torch.Generator().manual_seed(1);f=torch.randperm(300,generator=g)
def cv(z,T=1.):
    o=0
    for k in range(5):
        te=f[k::5];ms=torch.ones(300,dtype=bool);ms[te]=0;b=cal(z[ms],T);o+=((z[te]/T+b).argmax(1)==Y[te]).sum().item()
    return round(o/300,3)
with torch.no_grad():
    z=m(X);b=cal(z);print('uniform offsets',b.numpy(),'acc',acc(z+b),'cv',cv(z))
    C=np.zeros((10,10),int);np.add.at(C,(y,(z+b).argmax(1).numpy()),1);print(C)
    for T in(.5,.7,1.5,2,3):print('T',T,acc(z/T+cal(z,T)),cv(z,T))
    SV=[torch.linalg.svd(l.weight,full_matrices=False) for l in m.l]
    for name,rng in(('l1-7',range(1,8)),('l3-7',range(3,8)),('l2-6',range(2,7))):
        for dirs in((2,),(3,),(4,),(2,3),(2,3,4)):
            r=[]
            for gain in(1.1,1.2,1.35,1.5):
                q=copy.deepcopy(m)
                for i in rng:
                    U,S,V=SV[i];S=S.clone();S[list(dirs)]*=gain;q.l[i].weight.copy_((U*S)@V)
                zz=q(X);r.append((acc(zz),cv(zz)))
            print(name,dirs,r)
    # where does the offset sit? centred activations: contribution of mean vs bias at the output
    h=X.flatten(1)
    for l in m.l[:-1]:h=l(h).relu()
    print('W8*mean(h)',(m.l[8].weight@h.mean(0)).numpy(),'bias',m.l[8].bias.numpy())
