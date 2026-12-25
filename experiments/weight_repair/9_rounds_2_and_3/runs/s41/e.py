from model import *
x,y,_,_=diag();X=torch.from_numpy(np.asarray(x)).unsqueeze(1)*5;y=torch.as_tensor(np.asarray(y))
def recal(layers,mean=True,var=True):
    m=load();h=X
    with torch.no_grad():
        for i,l in enumerate(m.f):
            if i in layers:
                if mean:l.running_mean.copy_(h.mean((0,2)))
                if var:l.running_var.copy_(h.var((0,2)))
            h=l(h)
        lg=m.fc(h.mean(2)+h.max(2)[0])
    return (round((lg.argmax(1)==y).float().mean().item(),3),round(F.cross_entropy(lg,y).item(),3))
for L in [(1,),(4,),(7,),(10,),(1,4),(1,4,7),(1,4,7,10),(4,7,10),(7,10)]:
    print(L,recal(L),"meanonly",recal(L,var=False),"varonly",recal(L,mean=False))
# input gain
for g in (1,2,3,3.3,4,6):
    with torch.no_grad():
        m=load();lg=forward(m,np.asarray(x)*g);print("gain",g,(lg.argmax(1)==y).float().mean().item(),F.cross_entropy(lg,y).item())
