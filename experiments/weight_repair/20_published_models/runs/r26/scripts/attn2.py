import torch, numpy as np, sys, collections
sys.path.insert(0, "~/nets8/r26")
import model as M
import torch.nn.functional as F
m = M.load()
vocab = open("~/nets8/r26/vocab.txt").read().split("\n")
x, y, names, text = M.diag()
heads=[(0,2),(0,10),(1,0),(1,9)]
tgt={h:collections.Counter() for h in heads}; 
with torch.no_grad():
    for ids in x[:40]:
        t=torch.tensor([list(ids)]); T=t.shape[1]
        h=m.norm(m.word(t)+m.pos.weight[:T]); mk=(t!=0)[:,None,None,:]
        for li,l in enumerate(m.layers):
            f=lambda z: z(h).view(1,T,12,64).transpose(1,2)
            q,k,v=f(l.q),f(l.k),f(l.v)
            A=((q@k.transpose(-1,-2))/8.0).masked_fill(~mk,float('-inf')).softmax(-1)
            for (hl,hh) in heads:
                if hl==li:
                    am=A[0,hh].argmax(-1)  # per query
                    for qi in range(1,T-1):
                        if ids[qi]!=0: tgt[(hl,hh)][vocab[ids[int(am[qi])]]]+=1
            a=(A@v).transpose(1,2).reshape(1,T,768)
            h=l.norm1(h+l.o(a)); h=l.norm2(h+l.down(F.gelu(l.up(h))))
for k in heads: print(k, tgt[k].most_common(6))
