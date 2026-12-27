import torch, numpy as np, sys, math
sys.path.insert(0, "~/nets8/r26")
import model as M
import torch.nn.functional as F
m = M.load()
x, y, names, text = M.diag()
ent = np.zeros((6,12)); cnt=0; selfw=np.zeros((6,12)); cls_att=np.zeros((6,12))
with torch.no_grad():
    for ids in x[:40]:
        t = torch.tensor([list(ids)]); T=t.shape[1]
        h = m.norm(m.word(t)+m.pos.weight[:T]); mk = (t!=0)[:,None,None,:]
        for li,l in enumerate(m.layers):
            f=lambda z: z(h).view(1,T,12,64).transpose(1,2)
            q,k=f(l.q),f(l.k)
            s=(q@k.transpose(-1,-2))/8.0
            s=s.masked_fill(~mk, float('-inf')); A=s.softmax(-1)  # 1,12,T,T
            e=-(A*torch.log(A+1e-12)).sum(-1).mean(-1)[0]  # per head
            ent[li]+=e.numpy(); selfw[li]+=torch.diagonal(A[0],dim1=-2,dim2=-1).mean(-1).numpy()
            cls_att[li]+=A[0,:,:,0].mean(-1).numpy()
            # advance
            a=(A@f(l.v)).transpose(1,2).reshape(1,T,768)
            h=l.norm1(h+l.o(a)); h=l.norm2(h+l.down(F.gelu(l.up(h))))
        cnt+=1
ent/=cnt; selfw/=cnt; cls_att/=cnt
print("max entropy log(T) approx", round(math.log(30),2))
for li in range(6):
    print("L%d entropy"%li, np.round(ent[li],2).tolist())
    print("L%d self  "%li, np.round(selfw[li],2).tolist())
    print("L%d tokCLS"%li, np.round(cls_att[li],2).tolist())
