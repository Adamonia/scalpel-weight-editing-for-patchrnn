import sys;sys.path.insert(0,"/home/claude/runs14/y28")
import torch,numpy as np,model as M
from collections import Counter
torch.set_num_threads(1)
m=M.load();X,y,names,texts=M.diag()
Xs=X[:40];Lm=max(len(a) for a in Xs)
x=torch.tensor([list(a)+[M.PAD]*(Lm-len(a)) for a in Xs]);mk=x!=M.PAD
targets={0:[10],3:[8],5:[7,3],7:[1,7],9:[1],2:[7]}
with torch.no_grad():
    h=m.norm(m.word(x)+m.pos.weight[:x.shape[1]])
    for li,l in enumerate(m.layers):
        B,T,D=h.shape
        f=lambda z:z(h).view(B,T,12,64).transpose(1,2)
        q,k=f(l.q),f(l.k)
        s=((q@k.transpose(-1,-2))/8.0).masked_fill(~mk[:,None,None,:],float('-inf'))
        A=s.softmax(-1)
        for hd in targets.get(li,[]):
            am=A[:,hd].argmax(-1)  # B,T
            pos=Counter();tok=Counter()
            for b in range(B):
                for t in range(int(mk[b].sum())):
                    pos[int(am[b,t])]+=1
                    tok[int(x[b,int(am[b,t])])]+=1
            print(f"L{li}H{hd} argmax-pos top",pos.most_common(4),"argmax-token top",tok.most_common(4))
        h=l(h,mk[:,None,None])
