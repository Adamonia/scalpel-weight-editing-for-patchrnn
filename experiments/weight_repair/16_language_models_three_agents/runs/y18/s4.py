from model import *
m=load();x,y,c,t=diag();y=torch.tensor(y)
idx=list(range(0,300,3));X=[x[i] for i in idx];Y=y[idx]
mods=[(n,mm) for n,mm in m.named_modules() if type(mm) in(RLin,REmb)]
def setc(mm,on): mm.__class__=(RLin if on else nn.Linear) if isinstance(mm,nn.Linear) else (REmb if on else nn.Embedding)
def ev(tag):
    O=forward(m,X);print(tag,round((O.argmax(1)==Y).float().mean().item(),3),round(F.cross_entropy(O,Y).item(),3),flush=True)
for n,mm in mods: setc(mm,False)
ev("float")
for n,mm in mods:
    setc(mm,True);ev(n);setc(mm,False)
