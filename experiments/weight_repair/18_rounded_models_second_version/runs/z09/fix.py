from model import *
import json
m=load();x,y,c,t=diag()
bns={n:mod for n,mod in m.named_modules() if isinstance(mod,nn.BatchNorm2d)}
for mod in bns.values():
    mod.train();mod.momentum=None;mod.reset_running_stats()
with torch.no_grad():
    for i in range(0,300,100): forward(m,x[i:i+100])
ed=[dict(op="vector",name=n+"."+b,axis=0,mode="set",values=getattr(mod,b).tolist()) for n,mod in bns.items() for b in ("running_mean","running_var")]
json.dump(ed,open("edits.json","w"))
m.eval()
with torch.no_grad(): print((torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)]).argmax(1).numpy()==np.asarray(y)).mean())
