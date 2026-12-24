"""Uniform interface: get(case, seed) -> model, forward, inputs, labels, split, repair options."""
import sys,json,copy,time;sys.path.insert(0,'/home/claude/zoo');sys.path.insert(0,'/home/claude/adamonia/scalpel-weight-editing-for-patchrnn')
import numpy as np,torch,torch.nn as nn;from scalpel import edits as Ed
Z='/home/claude/zoo/';V=lambda n,v,mode='scale',axis=0:dict(op='vector',name=n,axis=axis,mode=mode,values=[float(x) for x in v])
def apply(m,E):
    for e in E: Ed.apply(m,e,lambda _:None)
    return m
def get(case,sd):
    k=case[0];g=np.random.default_rng(7)
    if k=='A':
        import quant as Q;name,bits=case[2:].split(':');Q.QConv.bits=int(bits);Q.QConv.mode='tensor';X=Q.images();p=np.random.default_rng(0).permutation(1000);X,y=X[p],p;m=Q.build(name)
        def opts(m,X,y): 
            e=Q.equalize(m);b=Q.bias_fix(copy.deepcopy(m),X[:100]);m2=apply(copy.deepcopy(m),e);return {'equalize':e,'bias':b,'both':e+Q.bias_fix(m2,X[:100])}
        return m,lambda m,x:m(Q.prep(x)),X,y,(300,300,400),opts
    import cases as K
    if k=='B':
        s,n=torch.load(Z+f'ck/B_{sd}.pt',weights_only=False);m=K.ResCNN();m.load_state_dict(s);_,_,X,y=K.data_B();fw=lambda m,x:m(K.imgs(x))
        def opts(m,X,y):
            w=m.fc.weight.detach().norm(dim=1).numpy();pr=np.log(n/n.sum());o={}
            for t in(.5,1,1.5,2,3): f=(w/w.mean())**-t;o[f'norm {t}']=[V('fc.weight',f)];o[f'norm {t}, bias 0']=[V('fc.weight',f),V('fc.bias',np.zeros(10),'set')]
            for t in(.25,.5,.75,1,1.5): o[f'prior {t}']=[V('fc.bias',-t*(pr-pr.mean()),'add')]
            return best(m,fw,o,X,y)
        return m.eval(),fw,X[:5600],y[:5600].copy(),(300,300,5000),opts
    if k in 'CE':
        W,y,_,_,te=K.split_audio()
        if k=='C':
            st=torch.load(Z+f'ck/C_{sd}.pt',weights_only=True);ms=[]
            for s in st: q=K.MLP(L=K.C_L);q.load_state_dict(s);ms.append(q.eval())
            fw=lambda m,x:m(torch.from_numpy(np.asarray(x)))
            @torch.no_grad()
            def opts(m,X,y):          # REPAIR: give every neuron the mean and spread of its parents, layer by layer
                x=torch.from_numpy(X[:300]);P=[K.pre(q,x)+[q(x)] for q in ms[1:]];E=[];h=x.flatten(1)
                for i,l in enumerate(m.l):
                    a=l(h);mu=sum(p[i].mean(0) for p in P)/len(P);sg=sum(p[i].std(0) for p in P)/len(P);f=(sg/a.std(0).clamp(min=1e-4)).clamp(max=20);d=mu-f*a.mean(0)
                    E+=[V(f'l.{i}.weight',f),V(f'l.{i}.bias',f),V(f'l.{i}.bias',d,'add')];h=torch.relu(f*a+d)
                return {'repair':E}
            return ms[0],fw,K.logmel(W[te]),y[te],(300,300,900),opts
        m=K.Wave();m.load_state_dict(torch.load(Z+f'ck/E_{sd}.pt',weights_only=True));fw=lambda m,x:m(K.wav(x))
        @torch.no_grad()
        def opts(m,X,y):
            q=copy.deepcopy(m).train();N=[(n,x) for n,x in q.named_modules() if isinstance(x,nn.BatchNorm1d)]
            for _,x in N: x.momentum=1.
            fw(q,X[:300]);return {'statistics':[e for n,x in N for e in(V(n+'.running_mean',x.running_mean,'set'),V(n+'.running_var',x.running_var,'set'))]}
        return m.eval(),fw,K.new_mic(W[te]),y[te],(300,300,900),opts
    import text as T
    rep=case[2:];m=T.Net(rep);m.load_state_dict(torch.load(Z+f'ck/D_{rep}_{sd}.pt',weights_only=True));d=T.D_split()[:4600];U=np.empty(len(d),object);U[:]=T.enc(rep,[u for u,_ in d]);old,new=T.old_new(sd);fw=lambda m,x:m(T.pack(list(x)))
    def opts(m,X,y):
        w=m.out.weight.detach().norm(dim=1).numpy();g=w[old].mean()/w[new].mean();o={}
        for t in(1,1.5,2):
            for b in(0,.5,1,1.5,2,3): f=np.ones(len(w));f[new]=g**t;a=np.zeros(len(w));a[new]=-b;o[f'align {t} shift {b}']=[V('out.weight',f)]+([V('out.bias',a,'add')] if b else [])
        return best(m,fw,o,X,y)
    return m.eval(),fw,U,np.array([y for _,y in d]),(300,300,4000),opts
@torch.no_grad()
def pred(m,fw,X,bs=100): m.eval();return np.concatenate([fw(m,X[i:i+bs]).argmax(1).numpy() for i in range(0,len(X),bs)])
def best(m,fw,o,X,y):           # choose one option on the labelled diag sentences
    s={k:np.mean(pred(apply(copy.deepcopy(m),e),fw,X)==y) for k,e in o.items()};k=max(s,key=s.get);return {k:o[k]}
def finetune(m,fw,X,y,lr,ep,sd,head=None,bs=32):
    torch.manual_seed(sd);g=np.random.default_rng(sd);m=copy.deepcopy(m);P=list(m.parameters())
    if head: [p.requires_grad_(False) for p in P];P=[p for n,p in m.named_parameters() if n.startswith(head)]
    [p.requires_grad_(True) for p in P];o=torch.optim.AdamW(P,lr,weight_decay=0.);T=ep*(len(y)//bs+1);sc=torch.optim.lr_scheduler.LambdaLR(o,lambda k:max(.02,1-k/T));yy=torch.as_tensor(y);m.eval()
    for e in range(ep):
        p=g.permutation(len(y))
        for i in range(0,len(p),bs): l=nn.functional.cross_entropy(fw(m,X[p[i:i+bs]]),yy[p[i:i+bs]]);o.zero_grad();l.backward();o.step();sc.step()
    return m.eval()
