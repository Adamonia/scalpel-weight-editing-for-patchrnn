from model import *
import json,copy
m=load();m.body[2].sh.weight.data=torch.tensor(json.load(open("e1.json"))[0]["value"])
exec(open("d.py").read().split("m=load();")[0])
x,y,names,t=diag();Y=torch.tensor(np.asarray(y))
exec("def ev():"+open("d.py").read().split("def ev():")[1].split("# per-class")[0])
for sel in [["body.2.b1"],["body.2.b2"],["body.2.b1","body.2.b2"]]:
    mm=copy.deepcopy(m)
    for n in sel:
        b=mm.get_submodule(n);b.momentum=1.0;b.train()
        with torch.no_grad(): forward(mm,x)
        b.eval()
    with torch.no_grad(): o=forward(mm,x)
    print(sel,(o.argmax(1)==Y).float().mean().item(),F.cross_entropy(o,Y).item())
