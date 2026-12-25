import torch,numpy as np,copy
import model as M
from model import nn,F
x,y,c,_=M.diag();y=np.array(y);Q=M.stored
def ev(m,q=True,bs=50):
    M.stored=Q if q else (lambda w,bits=6:w)
    with torch.no_grad(): l=torch.cat([M.forward(m,x[i:i+bs]) for i in range(0,300,bs)])
    M.stored=Q;return l
acc=lambda l:round(float((l.argmax(1).numpy()==y).mean()),4)
# channel groups: (writers, readers); depthwise appear as both
def groups(m):
    B=[b for s in m.blocks for b in s];g=[]
    d=dict(m.named_modules());bn=[n for n in d if n.startswith("blocks.") and n.count(".")==2]
    g.append((["conv_stem"],[bn[0]+".conv_dw"]));g.append(([bn[0]+".conv_dw"],[bn[0]+".conv_pw"]))
    for n in bn[1:]: g+= [([n+".conv_pw"],[n+".conv_dw"]),([n+".conv_dw"],[n+".conv_pwl"])]
    w=[bn[0]+".conv_pw"];cur=[]
    for n in bn[1:]:
        if n.endswith(".0"): g.append((w,[r]) if 0 else (w,R+[n+".conv_pw"])) if (R:=[k+".conv_pw" for k in cur]) is not None else 0; w=[];cur=[]
        else: cur.append(n)
        w=w+[n+".conv_pwl"]
    g.append((w,[k+".conv_pw" for k in cur]+["conv_head"]));g.append((["conv_head"],["classifier"]))
    return g,d
