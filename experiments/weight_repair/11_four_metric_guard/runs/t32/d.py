from model import *
m=load();x,y,cn,t=diag()
p=dict(m.named_modules())
A=p['conv_stem'];B=p['blocks.0.0.conv_dw'];C=p['blocks.0.0.conv_pw']
acts={}
for n in ['conv_stem','blocks.0.0.conv_dw']:
    p[n].register_forward_hook(lambda mod,i,o,n=n:acts.__setitem__(n,o))
with torch.no_grad(): forward(m,x[::6])
a,b=acts['conv_stem'],acts['blocks.0.0.conv_dw']
print("ch | stem |w|max bias  act mean std max %>6 || dw |w|max bias act mean std %>6 | pw col norm")
for i in range(48):
    u=a[:,i];v=b[:,i]
    print(i,"%.3g %.3g %.3g %.3g %.3g %.2f || %.3g %.3g %.3g %.3g %.3g %.2f | %.3g"%(A.weight[i].abs().max(),A.bias[i],u.mean(),u.std(),u.max(),(u>6).float().mean(),B.weight[i].abs().max(),B.bias[i],v.mean(),v.std(),v.max(),(v>6).float().mean(),C.weight[:,i].norm()))
