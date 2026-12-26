from model import *
np.set_printoptions(linewidth=170,suppress=True,precision=3)
m=load();x,y,c,_=diag();y=np.asarray(y);X=torch.tensor(np.asarray(x)).flatten(1)
P={k:v.clone() for k,v in m.state_dict().items()}
def ev(lo):
    lo=torch.as_tensor(lo);return round(float((lo.argmax(1).numpy()==y).mean()),3),round(float(F.cross_entropy(lo,torch.tensor(y))),3)
def pm(lo,it=500):  # offsets so that mean softmax = class frequency
    b=np.zeros(10);pr=np.bincount(y)/len(y)
    for _ in range(it):
        q=torch.softmax(torch.tensor(lo+b),1).numpy().mean(0);b+=0.5*np.log(pr/q)
    return b-b.mean()
with torch.no_grad():
    lo=m(X).numpy().astype(float);print("base",ev(lo),"sum softmax",torch.softmax(torch.tensor(lo),1).sum(0).numpy(),np.bincount(y))
    for T in (.1,.2,.35,.5,.7,1.5): b=pm(lo*T);print("T",T,ev(lo*T),"with prior-matched bias",ev(lo*T+b),b/T)
    b=pm(lo);rng=np.random.default_rng(0);r=[]
    for _ in range(20):  # split half check
        i=rng.permutation(300);A,B=i[:150],i[150:];yy=y;y=yy[A];bb=pm(lo[A],200);y=yy;r.append(((lo[B]+bb).argmax(1)==y[B]).mean()-(lo[B].argmax(1)==y[B]).mean())
    print("split-half gain",np.mean(r),np.std(r))
    for i in range(9):
        o=[]
        for w in ("weight","bias"):
            for s in (0,.5,.8,1.25,2):
                if w=="weight" and s==0: continue
                k=f"l.{i}.{w}";m.load_state_dict({**P,k:P[k]*s});o.append((w[0],s)+ev(m(X)))
        print(i,o)
    for s in (0,3,10,-1): m.load_state_dict({k:(v*s if "bias" in k else v) for k,v in P.items()});print("all bias x",s,ev(m(X)))
    for i in range(9):  # row/column outlier structure and init distribution
        W=P[f"l.{i}.weight"];z=lambda t:(((t-t.median())/((t-t.median()).abs().median()*1.4826))).abs().max()
        U,S,V=torch.linalg.svd(W,full_matrices=False);R=W-(U[:,:20]*S[:20])@V[:20]
        print(i,"robust z rowmean %.1f colmean %.1f rownorm %.1f colnorm %.1f bias %.1f"%tuple(map(float,(z(W.mean(1)),z(W.mean(0)),z(W.norm(dim=1)),z(W.norm(dim=0)),z(P[f'l.{i}.bias'])))),"resid std %.4f kurt %.2f"%(R.std(),((R-R.mean())**4).mean()/R.var(unbiased=False)**2))
