from a3 import *
print('=====')
z=x
def ada2(m,a,zz=x,avg='pool'):
    h=torch.from_numpy(zz).unsqueeze(1)*5
    for l in m.f:
        if isinstance(l,nn.BatchNorm1d):
            mu=h.mean((0,2));v=h.var((0,2))
            if avg=='clip': v=h.var(2).log().mean(0).exp()
            l.running_mean.copy_((1-a)*l.running_mean+a*mu);l.running_var.copy_(l.running_var**(1-a)*v**a)
        h=l(h)
    return m
def pri(m,zz=x,it=100):  # label-free: class offsets so that mean predicted probability is uniform
    o=torch.cat([forward(m,zz[i:i+100]) for i in range(0,len(zz),100)]);b=torch.zeros(10)
    for _ in range(it): b-=.5*torch.log((o+b).softmax(1).mean(0)*10)
    m.fc.bias+=b;return m
q=np.array_split(np.argsort(s),5)
for a in (0,.25,.5,.75,1):
    p=met(ada2(load(),a),x);rep('ada blend %.2f'%a,p);print('   by loudness',[round(float((p==y)[i].mean()),2) for i in q])
    rep('   + prior',met(pri(ada2(load(),a)),x))
p=met(ada2(load(),1,avg='clip'),x);rep('clip-geo var',p)
for nm,fn in (('ada',lambda u:ada2(load(),1,u)),('ada+prior',lambda u:pri(ada2(load(),1,u),u)),('ada.5',lambda u:ada2(load(),.5,u)),('ada.5+prior',lambda u:pri(ada2(load(),.5,u),u))):
    acc=[]
    for sd in range(5):
        r=np.random.default_rng(sd).permutation(300);A,B=r[:150],r[150:]
        for u,v in((A,B),(B,A)): acc.append((met(fn(x[u]),x[v])==y[v]).mean())
    print('held-out',nm,round(np.mean(acc),4))
lo=x[q[0]];hi=x[q[4]]
for t,k in(('quiet',lo),('loud',hi)):
    fr2=k.reshape(len(k),40,128).std(2);print(t,'frame rms quantiles',np.quantile(fr2,[0,.1,.5,.9,1]))
    S=(np.abs(np.fft.rfft(k,axis=1))**2).mean(0);print('  band',[round(float(S[i*320:(i+1)*320].sum()/S.sum()),3) for i in range(8)])
print('class by quintile',[np.bincount(y[i],minlength=10) for i in q])
import json
m=ada2(load(),1);E=[]
for i in (1,4,7,10):
    for k in('running_mean','running_var'): E.append(dict(op='vector',name=f'f.{i}.{k}',axis=0,mode='set',values=[float(t) for t in getattr(m.f[i],k)]))
json.dump(E,open('ada.json','w'))
