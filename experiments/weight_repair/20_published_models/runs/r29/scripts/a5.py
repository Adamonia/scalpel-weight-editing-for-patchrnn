import time,torch,numpy as np,model as M
T=time.time()
m=M.load();x,y,c,t=M.diag();y=np.array(y);s=np.load(M.HERE+'s.npy');V=open(M.HERE+'vocab.txt').read().split('\n')
W0=m.word.weight.clone();N=W0.norm(dim=1);D={w:i for i,w in enumerate(V)}
print('norms',[(w,round(N[D[w]].item(),2)) for w in 'the . people you fuck idiot trans immigrants white muslim gay disabled women clown planet garbage doomed cake christian communist cuba liar execution weapons ottawa alaska'.split()])
mn=np.array([min(N[j].item() for j in a) for a in x])
for a,b in((0,.05),(.05,.2),(.2,.5),(.5,.8),(.8,1),(1,2)):
    k=(mn>=a)&(mn<b)
    if k.any():print('min norm',a,b,'n',k.sum(),'err',((s>0)!=y)[k].mean().round(3))
def met(s):
    p=s>0;tp=(p&(y==1)).sum();tn=(~p&(y==0)).sum();fp=(p&(y==0)).sum();fn=(~p&(y==1)).sum()
    f=(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn))/2;mc=(tp*tn-fp*fn)/np.sqrt(float(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return 'acc %.4f bal %.4f f1 %.4f mcc %.4f auc %.4f cm %s'%((tp+tn)/len(y),(tp/(tp+fn)+tn/(tn+fp))/2,f,mc,(s[y==1][:,None]>s[y==0][None]).mean(),(tn,fp,fn,tp))
print('base',met(s))
def soft(W,target):   # inverse soft-threshold: add delta*sign to surviving coordinates until the norm is target
    lo=torch.zeros(len(W),1);hi=torch.full((len(W),1),.2);live=(W.abs()>2e-3)*W.sign()
    for _ in range(20):
        d=(lo+hi)/2;g=(W+d*live).norm(dim=1,keepdim=True)<target;lo=torch.where(g,d,lo);hi=torch.where(g,hi,d)
    return W+lo*live
def run(name,k,R):
    W=W0.clone();W[k]=R(W0[k]);m.word.weight.data=W;K=set(torch.where(k)[0].tolist())
    j=[i for i in range(len(x)) if K&set(x[i])];r=s.copy();r[j]=M.forward(m,[x[i] for i in j])[:,1].numpy()
    e0=(s>0)==y;e1=(r>0)==y
    print(name,'rows',int(k.sum()),'samples',len(j),met(r),'fixed',int((e1&~e0).sum()),'broken',int((e0&~e1).sum()),'t%.0f'%(time.time()-T),flush=True)
sc=lambda t:lambda A:A/A.norm(dim=1,keepdim=True)*t
for name,k,R in (('scale .1-1 to 1.2',(N>.1)&(N<1),sc(1.2)),('scale .1-1.2 to 1.4',(N>.1)&(N<1.2),sc(1.4)),('soft .1-1.2 to 1.4',(N>.1)&(N<1.2),lambda A:soft(A,1.4))):
    run(name,k,R)
    if time.time()-T>75: break
