from model import *
m=load();x,y,cn,t=diag()
X=torch.from_numpy(np.asarray(x)).flatten(1);Y=torch.from_numpy(np.asarray(y)).long()
torch.set_printoptions(linewidth=150,sci_mode=False)
with torch.no_grad():
    h=X
    for l in m.l[:-1]: h=F.relu(l(h))
    W=m.l[-1].weight;on=(h>0).float().mean(0);d=on==0
    for n,s in (("dead",d),("live",~d)):
        print(n,"rowmean",(W[:,s].mean(1)*1000).numpy().round(2),"rowstd",(W[:,s].std(1)*1000).numpy().round(1))
    act=h.mean(0)
    print("logit parts meanact",(W@act).numpy().round(1))
    Z=h@W.T+m.l[-1].bias
    print("mean logit all",Z.mean(0).numpy().round(2))
    # per-class offsets that balance the mean softmax (label-free)
    o=torch.zeros(10)
    for _ in range(500): o+=0.3*(0.1-F.softmax(Z+o,1).mean(0))
    print("balance offsets",o.numpy().round(2),"acc",float(((Z+o).argmax(1)==Y).float().mean()))
