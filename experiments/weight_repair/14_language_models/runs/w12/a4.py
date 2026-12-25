from model import *
X,y,c,t=diag();y=torch.tensor(list(y));O0=torch.load("o0.pt")
m=load();H=[]
m.out.register_forward_pre_hook(lambda M,a:H.append(a[0].detach()))
q=sorted(range(300),key=lambda i:len(X[i]));forward(m,X);T=torch.zeros(300,768);T[torch.tensor(q)]=torch.cat(H);torch.save(T,"h.pt")
W=m.out.weight.clone();b=m.out.bias.clone()
def met(O):
    p=O.argmax(1);cl=y.unique();C=torch.zeros(193,193);C.index_put_((y,p),torch.ones(300),accumulate=True)
    r=C.diag()/C.sum(1).clamp(min=1);pr=C.diag()/C.sum(0).clamp(min=1);f=2*r*pr/(r+pr).clamp(min=1e-9);u=C.sum(0)+C.sum(1)>0
    a=C.sum(1);d=C.sum(0);s=C.diag().sum();mc=(s*300-(a*d).sum())/(((90000-(a*a).sum())*(90000-(d*d).sum()))**.5)
    return [round(float(v),4) for v in (s/300,r[cl].mean(),f[u].mean(),mc)]+[round(float(F.cross_entropy(O,y)),3)]
if __name__=="__main__":
    print("base",met(T@W.T+b),"consistency",float((T@W.T+b-O0).abs().max()))
    top=W.norm(dim=1).topk(10).indices;u=F.normalize(F.normalize(W[top],dim=1).mean(0),dim=0);s=W@u
    print("h.u",float((T@u).mean()),float((T@u).std()),"h norm",float(T.norm(dim=1).mean()))
    for a in (.25,.5,.75,1): print("A equalise u",a,met(T@(W-a*(s-s.median())[:,None]*u).T+b))
    pi=O0.softmax(1).mean(0)
    for tau in (-.3,.1,.2,.3,.5,.8,1.2): print("B logadj",tau,met(O0-tau*pi.log()))
    Wn=W/W.norm(dim=1,keepdim=True)*W.norm(dim=1).mean();print("norm rows",met(T@Wn.T+b));print("no bias",met(T@W.T))
    Wc=W-W.mean(0);unseen=O0.max(0).values.argsort()[:24];r=(W-(W@u)[:,None]*u).norm(dim=1)
    print("lowest max logit",[(c[i],round(float(O0[:,i].max()),1),round(float(s[i]),2),round(float(r[i]),3)) for i in unseen])
    pc,_=O0.softmax(1).max(1);ok=O0.argmax(1)==y
    for lo,hi in((0,.3),(.3,.5),(.5,.7),(.7,.9),(.9,1.01)):
        k=(pc>=lo)&(pc<hi);print("conf",lo,int(k.sum()),float(ok[k].float().mean()))
