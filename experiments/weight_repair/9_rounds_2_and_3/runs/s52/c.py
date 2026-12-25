exec(open("b.py").read().split("W=[p")[0])
with torch.no_grad():
    for n,p in m.named_parameters():
        out=[]
        for s in (0,0.5,0.75,1.33,2,-1):
            o=p.clone();p.mul_(s);out.append((s,round(ev()[0],3),round(ev()[1],2)));p.copy_(o)
        print(n,out)
    for n,p in m.named_parameters():
        if p.dim()<2: continue
        best=[]
        for ax in (0,1):
            for j in range(p.shape[ax]):
                v=p.select(ax,j);o=v.clone()
                for s in (0,-1):
                    v.copy_(o*s);best.append((*ev(),ax,j,s))
                v.copy_(o)
        best.sort(key=lambda r:(-r[0],r[1]));print(n,"top",[(round(a,3),round(b,2),c,d,e) for a,b,c,d,e in best[:4]])
    deg=torch.bincount(EDGES[1],minlength=len(FEATURES))[torch.as_tensor(x)]
    ok=(forward(m,x).argmax(1)==y).float()
    for lo,hi in ((0,1),(2,3),(4,9),(10,999)): k=(deg>=lo)&(deg<=hi);print("deg",lo,hi,int(k.sum()),ok[k].mean().item())
