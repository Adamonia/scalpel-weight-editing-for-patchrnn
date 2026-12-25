# rebuild out rows 138,161 from sibling rows + label-free feature split
import torch,numpy as np,json,re
from model import *
m=load();x,_,c,t=diag()
H=[];m.out.register_forward_hook(lambda mod,i,o:H.append(i[0]))
with torch.no_grad(): l=forward(m,x)
H=H[0];p=l.argmax(1).numpy();W=m.out.weight.detach().clone();b=m.out.bias.detach().clone()
S=W/W.norm(dim=1,keepdim=True);G=S@S.T;G.fill_diagonal_(-2);k=float(np.median((W-W[G.argmax(1)]).norm(dim=1).numpy()))
E=[]
for a,q in [(137,138),(160,161)]:
    idx=np.where(p==a)[0];X=H[idx]
    if q==138:   # 2-means, start on the first principal axis
        Xc=X-X.mean(0);g=(Xc@torch.linalg.svd(Xc,full_matrices=False)[2][0])>0
        for it in range(30): g=(X-X[g].mean(0)).norm(dim=1)<(X-X[~g].mean(0)).norm(dim=1)
        if l[idx,q][g].mean()<l[idx,q][~g].mean(): g=~g
    else:        # the intent name says "WithCondition": comparative words
        g=torch.tensor([bool(re.search(r"\b(larger|bigger|smaller|wider|narrower|higher|taller|lower|greater)\b",t[i])) for i in idx])
    m0,m1=X[~g].mean(0),X[g].mean(0);d=(m1-m0)/(m1-m0).norm()
    w=W[a]+k*d; bq=b[a]-k*float(d@(m0+m1)/2)
    print(q,"split",int((~g).sum()),int(g.sum()),"gap",float((m1-m0).norm()),"k",k,"bias",float(bq))
    E+=[{"op":"tensor","name":"out.weight","mode":"set","index":[q,None],"value":w.tolist()},
        {"op":"tensor","name":"out.bias","mode":"set","index":[q],"value":float(bq)}]
json.dump(E,open("edit.json","w"))
m.out.weight.data[138]=torch.tensor(E[0]["value"]);m.out.weight.data[161]=torch.tensor(E[2]["value"]);m.out.bias.data[138]=E[1]["value"];m.out.bias.data[161]=E[3]["value"]
H=[];
with torch.no_grad(): pn=forward(m,x).argmax(1).numpy()
y=np.array(diag()[1]);print("acc",(pn==y).mean(),[(int(((pn==y)&(y==j)).sum()),int((y==j).sum())) for j in (137,138,160,161)])
