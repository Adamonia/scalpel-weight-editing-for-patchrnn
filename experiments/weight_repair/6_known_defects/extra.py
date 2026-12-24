import sys;from study import *
what=sys.argv[1]
if what=='A':
    import quant as Q
    st=lambda w,ax=None:w+(Q.fq(w.detach(),Q.QConv.bits)-w.detach())
    Q.QConv.forward=lambda s,x:s._conv_forward(x,st(s.weight),s.bias);Q.QLin.forward=lambda s,x:nn.functional.linear(x,st(s.weight),s.bias)
    for c in sys.argv[2:]:
        m,fw,X,y,_,_=get(c,0);r=[]
        for lr in(1e-5,1e-4,1e-3): t=time.time();q=finetune(m,fw,X[:300],y[:300],lr,4,0,bs=20);p=pred(q,fw,X);r.append((np.mean(p[300:600]==y[300:600]),lr,100*np.mean(p[600:]==y[600:]),p));print('  ',c,lr,'guard %.1f'%(100*r[-1][0]),'%.0fs'%(time.time()-t),flush=True)
        b=max(r,key=lambda z:z[0]);z=np.load('out/'+c.replace(':','_')+'_0.npz');k=json.load(open('out/'+c.replace(':','_')+'_0.json'))['repair'];s=z['opt '+k][600:]==y[600:];f=b[3][600:]==y[600:]
        from scipy.stats import binomtest;u,v=int((s&~f).sum()),int((f&~s).sum());print('X1',c,'fine-tuned holdout %.1f (lr %g) | Scalpel %.1f | p=%.2g'%(b[2],b[1],100*s.mean(),binomtest(u,u+v).pvalue),flush=True)
else:
    for c in('B','C','E','D:word','D:sub','D:char'):
        for sd in(0,1,2):
            m,fw,X,y,(a,b,h),opts=get(c,sd);X,y=X[:a+b+h],np.asarray(y[:a+b+h]);G,Hs=slice(a,a+b),slice(a+b,None);k=json.load(open(f"out/{c.replace(':','_')}_{sd}.json"))['repair'];rep=apply(copy.deepcopy(m),opts(copy.deepcopy(m),X[:a],y[:a])[k]);o=[]
            for nm,m0,n in(('ft30',m,30),('ft100',m,100),('ft300',m,300),('scalpel+ft300',rep,300)):
                z=(-1,)
                for lr in(3e-4,1e-3): q=finetune(m0,fw,X[:n],y[:n],lr,30,sd);g=np.mean(pred(q,fw,X[G])==y[G]);z=max(z,(g,100*np.mean(pred(q,fw,X[Hs])==y[Hs])),key=lambda t:t[0])
                o.append(f'{nm} {z[1]:.1f}')
            print('X2',c,sd,'original %.1f scalpel %.1f |'%(100*np.mean(pred(m,fw,X[Hs])==y[Hs]),100*np.mean(pred(rep,fw,X[Hs])==y[Hs])),' '.join(o),flush=True)
