exec(open('b.py').read().split("names=")[0])
W=m.l1.weight.data.clone();res=[];b0=ev(m)[1]
for i in range(63):
    for j in range(i+1,63):
        m.l1.weight.data=W.clone();m.l1.weight.data[:,[i,j]]=W[:,[j,i]]
        acc,l=ev(m);res.append((l-b0,i,j,acc))
m.l1.weight.data=W;res.sort();print([(round(r[0],3),r[1],r[2],round(float(r[3]),3)) for r in res[:6]])
# unit activation stats
with torch.no_grad():
    h=a
    for n in ['l1','l2','l3']:
        h=F.relu(getattr(m,n)(h));r=(h>0).float().mean(0);print(n,np.histogram(r,bins=[0,1e-9,.1,.3,.5,.7,.9,.999,1.01])[0])
