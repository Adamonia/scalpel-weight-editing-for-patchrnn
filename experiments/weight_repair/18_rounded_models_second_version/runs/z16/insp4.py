from model import *
m=load();x,y,c,t=diag();y=np.array(y)
S={}
def hk(n):
    def f(mod,i,o):
        a=i[0].double();S.setdefault(n,[0,0,0]);s=S[n];s[0]=s[0]+a.sum((0,2,3));s[1]=s[1]+(a*a).sum((0,2,3));s[2]+=a.numel()//a.shape[1]
    return f
mods=dict(m.named_modules())
for n,mod in mods.items():
    if isinstance(mod,nn.BatchNorm2d): mod.register_forward_hook(hk(n))
with torch.no_grad(): out=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)])
rows=[]
for n,(a,b,k) in S.items():
    mod=mods[n];mu=a/k;v=b/k-mu*mu;rv=mod.running_var.double()
    d=(mu-mod.running_mean)/rv.sqrt().clamp(min=1e-3);r=((v+1e-4)/(rv+1e-4))
    for j in range(len(mu)):
        sc=max(abs(float(d[j])),abs(float(np.log(r[j])))*1.5)
        if rv[j]>1e-2: rows.append((sc,n,j,float(d[j]),float(r[j]),float(rv[j]),float(mod.weight[j]),float(mod.bias[j])))
for r in sorted(rows,reverse=True)[:25]: print("%.2f %s %d d %.2f r %.3f rv %.3f g %.2f b %.2f"%r)
p=out.argmax(1).numpy()
cnt=np.bincount(p,minlength=100);tc=np.bincount(y,minlength=100)
b=m.classifier.bias
for i in np.argsort(cnt-tc)[[0,1,2,3,-4,-3,-2,-1]]: print(i,c[i],"pred",cnt[i],"true",tc[i],"bias %.2f"%b[i],"norm %.2f"%m.classifier.weight[i].norm(),"meanlogit %.2f"%out[:,i].mean())
