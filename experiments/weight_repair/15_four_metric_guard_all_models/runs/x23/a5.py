import json,copy
exec(open('a4.py').read().split("print(c)")[0].replace('\nlo=','\nlo='))
def met(p):
    C=np.zeros((10,10));np.add.at(C,(y,p),1);r=C.diagonal()/C.sum(1);f=2*C.diagonal()/(C.sum(0)+C.sum(1));return np.array([(p==y).mean(),r.mean(),f.mean()]),r
order=[2,0,7,6,9,4,3,5,1,8]  # rank by NNLS prior
g=np.zeros(10);g[order]=100.**(-np.arange(10)/9);g/=g.sum();print('geometric prior',g)
def sweep(l,t):
    for tau in(0,.75,1,1.25,1.5,2): print(t,tau,*met((l-tau*np.log(g)).argmax(1)))
sweep(lo,'bias')
cw=torch.tensor(1/np.bincount(y)[y]/10).float()[:,None,None,None]
for blend in(.5,1):
    m=load()
    for i in range(3):
        for k in('b1','b2'):
            b=getattr(m.body[i],k);S={};h=b.register_forward_hook(lambda k_,i_,o:S.__setitem__('a',i_[0]));forward(m,x);h.remove()
            a=S['a'];mu=(a*cw).sum(0).mean((1,2));v=((a-mu[None,:,None,None])**2*cw).sum(0).mean((1,2))
            b.running_mean.lerp_(mu,blend);b.running_var.lerp_(v,blend)
    sweep(forward(m,x).numpy(),f'BN{blend}')
a=-np.log(g);a-=a.mean()
json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":[float(v) for v in a]}],open('edit1.json','w'))
