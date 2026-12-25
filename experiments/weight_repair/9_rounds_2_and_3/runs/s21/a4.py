import torch,numpy as np,copy
import model as M
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=M.load();x,y,c,_=M.diag();Y=torch.tensor(y);X=torch.from_numpy(x)
acc=lambda z:(z.argmax(1)==Y).float().mean().item()
pc=lambda z:np.array([(z.argmax(1)==Y)[Y==k].float().mean().item() for k in range(10)])
with torch.no_grad():
    n=m.l[0].weight.norm(dim=0).reshape(32,33);print('W0 norm by mel',n.mean(1).numpy()*100);print('by time',n.mean(0).numpy()*100)
    print('x std time',X.std((0,1)).numpy()); print('frac at min',(X==X.min()).float().mean().item())
    print('INPUT: '+' '.join(f'shift{s}:{acc(m(X+s)):.3f}' for s in(-.6,-.3,.3,.6,1)),' '.join(f'gain{g}:{acc(m(X*g)):.3f}' for g in(.5,.75,1.3,2)))
    print('time roll',[(s,round(acc(m(torch.roll(X,s,2))),3)) for s in(-6,-4,-2,-1,1,2,4,6)]);print('mel roll',[(s,round(acc(m(torch.roll(X,s,1))),3)) for s in(-3,-2,-1,1,2,3)])
    print('flip t/m',acc(m(X.flip(2))),acc(m(X.flip(1))))
    for i in range(9):
        r=[]
        for part in('weight','bias'):
            for g in(0,.5,.8,1.25,2):
                q=copy.deepcopy(m);getattr(q.l[i],part).mul_(g);r.append(round(acc(q(X)),3))
        q=copy.deepcopy(m);W=q.l[i].weight;s=[]
        U,S,V=torch.linalg.svd(W,full_matrices=False)
        for k in(3,4,5,8,20):
            W.copy_(U[:,:k]*S[:k]@V[:k]);s.append(round(acc(q(X)),3))
        print(i,'w*',r[:5],'b*',r[5:],'rank',s)
    # duplicate units
    for i in range(9):
        W=torch.nn.functional.normalize(m.l[i].weight,dim=1);C=W@W.T-2*torch.eye(len(W));print('maxcos',i,'%.2f'%C.max().item(),'col %.2f'%((lambda V:(V.T@V-2*torch.eye(V.shape[1])).max().item())(torch.nn.functional.normalize(m.l[i].weight,dim=0))))
    # calibration in the large: per-class offsets b with mean softmax = class frequency
    def cal(z,Y,T=1.):
        b=torch.zeros(10);pr=(torch.bincount(Y,minlength=10)+0.)/len(Y)
        for _ in range(500): b+= (pr.log()-((z/T+b).softmax(1).mean(0)).log())*.5
        return b-b.mean()
    z=m(X);p=z.softmax(1).mean(0);print('mean softmax*300',(p*300).numpy(),'count',np.bincount(y))
    for T in(1.,2.):
        b=cal(z,Y,T);print('T',T,'offsets',b.numpy(),'acc',acc(z/T+b),pc(z/T+b))
    g=torch.Generator().manual_seed(0);B=torch.stack([(lambda I:cal(z[I],Y[I]))(torch.randint(300,(300,),generator=g)) for _ in range(60)]);print('boot sd',B.std(0).numpy())
    f=torch.randperm(300,generator=g);o=0
    for k in range(5):
        te=f[k::5];tr=torch.tensor([i for i in f.tolist() if i not in set(te.tolist())]);b=cal(z[tr],Y[tr]);o+=((z[te]+b).argmax(1)==Y[te]).sum().item()
    print('5fold acc',o/300)
