import sys,time,re;from study7 import *
C=eval(sys.argv[1])
for k,(case,sd) in C.items():
    m,fw,X,y,(a1,a2,a3),o=get(case,sd);y=np.asarray(y);nP=sum(p.numel() for p in m.parameters())/1e6
    if case[0]=='P':
        st=lambda w,ax=None:w+(Q.fq(w.detach(),Q.QConv.bits)-w.detach());Q.QConv.forward=lambda s,x:s._conv_forward(x,st(s.weight),s.bias);Q.QLin.forward=lambda s,x:nn.functional.linear(x,st(s.weight),s.bias)
        t=time.time();q=finetune(m,fw,X[:a1],y[:a1],1e-4,1,sd,None,bs=20);e=time.time()-t;t=time.time();pred(q,fw,X[a1:a1+a2]);g=time.time()-t;tot=12*e+3*g
    else:
        t=time.time();q=finetune(m,fw,X[:a1],y[:a1],1e-4,2,sd,None);e=(time.time()-t)/2;t=time.time();pred(q,fw,X[a1:a1+a2]);g=time.time()-t;tot=2*3*40*e+12*g
    print(k,case,'%.2fM params'%nP,'epoch %.2fs grid (upper estimate) %.1f min'%(e,tot/60),flush=True)
