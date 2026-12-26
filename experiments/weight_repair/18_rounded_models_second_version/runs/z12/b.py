import torch,numpy as np,model as M,copy
torch.set_num_threads(1)
m=M.load();x,y,c,t=M.diag()
def ev(m):
    with torch.no_grad():
        o=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
    return (o.argmax(1).numpy()==y).mean(), float(torch.nn.functional.cross_entropy(o,torch.from_numpy(np.asarray(y)).long())),o
a,l,o=ev(m);print(a,l,np.sort(np.bincount(o.argmax(1),minlength=100))[::-1][:10])
w=m.classifier.weight;n=w.norm(dim=1);print("cls norm",n.min(),n.median(),n.max(),m.classifier.bias.min(),m.classifier.bias.max())
def recal(mods):
    q=copy.deepcopy(m)
    bn=[b for nme,b in q.named_modules() if isinstance(b,torch.nn.BatchNorm2d) and mods(nme)]
    for b in bn: b.train();b.momentum=None;b.reset_running_stats()
    with torch.no_grad():
        for i in range(0,300,100): M.forward(q,x[i:i+100])
    q.eval();return q
print("recal all",ev(recal(lambda n:True))[:2])
for k in ["bn1","blocks.0","blocks.1","blocks.2","blocks.3","blocks.4","blocks.5","blocks.6","bn2"]:
    f=(lambda n,k=k:n==k) if k[:2]=="bn" else (lambda n,k=k:n.startswith(k))
    print(k,ev(recal(f))[:2])
