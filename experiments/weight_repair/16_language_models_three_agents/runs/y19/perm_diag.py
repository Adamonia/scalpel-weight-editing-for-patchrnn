import sys,torch,numpy as np,collections
sys.path.insert(0,"/home/claude/runs14/y19")
import model as M
torch.set_num_threads(1)
m=M.load()
d=torch.load("/home/claude/runs14/y19/feats.pt",weights_only=False)
F=d["F1"]; y=np.array(d["y"])
W=m.out.weight.detach().clone()
mu=F.mean(0)
Fc=F-mu
cnt=collections.Counter(y.tolist())
ok=[c for c in cnt if cnt[c]>=3]
print("classes with >=3 samples:",len(ok))
Wn=torch.nn.functional.normalize(W,dim=1)
hits=0; shifts=collections.Counter(); best=[]
for c in ok:
    mc=Fc[torch.tensor(y==c)].mean(0)
    s=(torch.nn.functional.normalize(mc,dim=0)@Wn.T)
    r=int(s.argmax())
    best.append((c,r,round(float(s[r]),3),round(float(s[c]),3)))
    hits+= (r==c); shifts[(r-c)%193]+=1
print("argmax row == class:",hits,"of",len(ok))
print("top shifts (r-c mod 193):",shifts.most_common(6))
print(best[:15])
