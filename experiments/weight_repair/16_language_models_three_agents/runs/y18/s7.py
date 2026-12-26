import model as M
from model import *
m=load();x,y,c,t=diag();y=torch.tensor(y)
idx=list(range(0,300,3));X=[x[i] for i in idx];Y=y[idx]
def ev(tag):
    O=forward(m,X);print(tag,round((O.argmax(1)==Y).float().mean().item(),3),round(F.cross_entropy(O,Y).item(),3),flush=True)
for a in [0.5,0.67,0.8,0.9,0.97,1.03,1.1,1.25,1.5,2]:
    M.q_=lambda w,s,a=a: torch.round(w/(s*a))*(s*a)
    ev(a)
M.q_=lambda w,s: torch.trunc(w/s)*s; ev("trunc")
M.q_=lambda w,s: (torch.floor(w/s)+.5)*s; ev("midrise")
M.q_=lambda w,s: torch.round(w/(s*15/16))*(s*15/16); ev("s=max/16")
