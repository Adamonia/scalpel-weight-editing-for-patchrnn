exec(open('a4.py').read().split('def trial')[0])
W=m.enc.layers
for l in (1,0):
    w=W[l].linear2.weight;res=[]
    for u in range(512):
        with torch.no_grad():
            old=w[:,u].clone();w[:,u]=0;r=ev(m);w[:,u]=old
        res.append((r[1],r[0],r[3],u))
    res.sort();print("layer",l,res[:8],res[-3:])
