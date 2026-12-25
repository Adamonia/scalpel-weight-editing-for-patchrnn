# sequential bias correction, block by block with cached block inputs; targets = raw-weight activation means
from common import *
import timm
def units(m):
    U=[('conv_stem',None)]
    return U
def tmeans(m,x):
    names=[n for n,_ in layers(m)];L=dict(layers(m));d={}
    def hk(n):
        def h(mod,i,o): d[n]=d.get(n,0)+(o.mean((2,3)) if o.dim()==4 else o).sum(0)
        return h
    H=[L[n].register_forward_hook(hk(n)) for n in names];o=run(m,x);[h.remove() for h in H]
    return {n:v/len(x) for n,v in d.items()},o
def seqbc(m,x,T):
    L=dict(layers(m));rev={id(v):k for k,v in L.items()}
    Mn=torch.tensor([.485,.456,.406]).view(1,3,1,1);S=torch.tensor([.229,.224,.225]).view(1,3,1,1)
    pre=lambda b:(torch.from_numpy(b).permute(0,3,1,2).float()/255-Mn)/S
    bl=[b for s in m.blocks for b in s]
    first=torch.nn.Sequential(m.conv_stem,m.bn1,bl[0])
    last=torch.nn.Sequential(m.conv_head,m.bn2,m.global_pool,m.classifier)
    seq=[(first,True)]+[(b,False) for b in bl[1:]]+[(last,False)]
    cur=x
    with torch.no_grad():
        for mod,p in seq:
            ch=lambda:(pre(cur[i:i+10]) if p else cur[i:i+10] for i in range(0,len(cur),10))
            for sub in mod.modules():
                if id(sub) not in rev: continue
                n=rev[id(sub)];acc=[]
                class Stop(Exception): pass
                def h(mm,i,o): acc.append((o.mean((2,3)) if o.dim()==4 else o).sum(0)); raise Stop
                hd=sub.register_forward_hook(h)
                for c in ch():
                    try: mod(c)
                    except Stop: pass
                hd.remove();sub.bias.add_(T[n]-sum(acc)/len(cur))
            cur=torch.cat([mod(c) for c in ch()])
    return cur
