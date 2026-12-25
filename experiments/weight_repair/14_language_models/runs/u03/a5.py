from model import *
np.set_printoptions(linewidth=200,precision=3,suppress=True)
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y);X=torch.from_numpy(x).flatten(1);yt=torch.from_numpy(y).long()
def fw(h,i):
    for l in m.l[i:-1]:h=F.relu(l(h))
    return m.l[-1](h)
acc=lambda o:round((o.argmax(1)==yt).float().mean().item(),3)
with torch.no_grad():
    H=[X]
    for l in m.l[:-1]:H.append(F.relu(l(H[-1])))
    print("base",acc(fw(X,0)))
    for i in range(9):   # single input-unit ablation for layer i
        h=H[i];r=[]
        for j in range(h.shape[1]):
            if i and h[:,j].max()==0:continue
            q=h.clone();q[:,j]=0 if i else q[:,j].mean();r.append((acc(fw(q,i)),j))
        r.sort();print("in L%d unit ablation worst"%i,r[:3],"best",r[-5:])
    for i in range(9):   # singular components, mean, bias
        W0=m.l[i].weight.data.clone();b0=m.l[i].bias.data.clone();U,S,V=torch.linalg.svd(W0,full_matrices=False);r=[]
        for k in range(6):
            t=[]
            for s in (0,.5,.75,1.25,1.5):
                m.l[i].weight.data=W0+(s-1)*S[k]*torch.outer(U[:,k],V[k]);t.append(acc(fw(H[i],i)))
            r.append(t)
        m.l[i].weight.data=W0-W0.mean();mr=acc(fw(H[i],i));m.l[i].weight.data=W0-W0.mean(1,keepdim=True);rr=acc(fw(H[i],i));m.l[i].weight.data=W0-W0.mean(0,keepdim=True);cr=acc(fw(H[i],i));m.l[i].weight.data=W0
        bs=[]
        for s in (-2,-1,0,.5,2,4,8):m.l[i].bias.data=b0*s;bs.append(acc(fw(H[i],i)))
        sh=[]
        for d in (-.2,-.1,-.05,-.02,.02,.05,.1,.2):m.l[i].bias.data=b0+d;sh.append(acc(fw(H[i],i)))
        m.l[i].bias.data=b0
        print("L%d sv-scale(0,.5,.75,1.25,1.5)"%i,r,"\n   rm mean",mr,"row",rr,"col",cr,"bias x(-2,-1,0,.5,2,4,8)",bs,"bias+(-.2..+.2)",sh)
