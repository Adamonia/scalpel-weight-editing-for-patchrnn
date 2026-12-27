from model import *
m=load();X,y,cn,t=diag();y=np.array(y)
def ev():
    L=forward(m,X);s=(L[:,1]-L[:,0]).numpy()
    r=np.argsort(np.argsort(s))+1;n1=y.sum()
    return round(float((r[y==1].sum()-n1*(n1+1)/2)/n1/(len(y)-n1)),3),round(float(((s>0)==y).mean()),3)
# zero each attention head output, then suspicious channels of norm1
for l in range(6):
    w=m.layers[l].o.weight.data
    for h in range(12):
        b=w[:,h*64:h*64+64].clone();w[:,h*64:h*64+64]=0;a=ev();w[:,h*64:h*64+64]=b
        print("head",l,h,*a,flush=True)
    for nm in("up","o"):
        mod=getattr(m.layers[l],nm);hk=mod.register_forward_hook(lambda *a:a[2]*0);print("zero",l,nm,*ev(),flush=True);hk.remove()
