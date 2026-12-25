exec(open("an2.py").read().split("with torch.no_grad():")[0])
def recal(layers,s=5):
    n=copy.deepcopy(m);h=X.unsqueeze(1)*s
    for i,mod in enumerate(n.f):
        if i in layers: mod.running_mean.copy_(h.mean((0,2)));mod.running_var.copy_(h.var((0,2)))
        h=mod(h)
    return n
with torch.no_grad():
    for L in([1],[4],[7],[10],[4,7,10],[1,4,7,10],[7,10]):print("recal",L,run(recal(L))[0])
    w=m.f[0].weight[:,0]
    F_=np.abs(np.fft.rfft(w.numpy(),256));print("peak bin",F_.argmax(1).tolist())
    print("peakiness",np.round(F_.max(1)/np.linalg.norm(F_,axis=1),2).tolist())
    for j in(1,4,7,10):
        b=m.f[j];
        print(j,"rv q",np.round(np.quantile(b.running_var.numpy(),[0,.5,1]),5),"rm q",np.round(np.quantile(b.running_mean.numpy(),[0,.5,1]),4),int(b.num_batches_tracked))
    # channel ablation
    base=torch.nn.functional.cross_entropy(forward(m,x),y).item();print("loss",base)
    for j in(0,3,6,9):
        res=[]
        for c in range(m.f[j].weight.shape[0]):
            a=[]
            for s in(-1,):
                n=copy.deepcopy(m);n.f[j].weight[c]*=s;n.f[j].bias[c]*=s
                a.append((torch.nn.functional.cross_entropy(forward(n,x),y).item()-base,c,run(n)[0]))
            res+=a
        res.sort();print("flip",j,[(c,round(d,3),round(ac,3)) for d,c,ac in res[:4]])
