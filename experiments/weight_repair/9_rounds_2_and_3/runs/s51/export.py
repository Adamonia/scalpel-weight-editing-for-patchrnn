import torch,json
q=torch.load('clip_6_8.pt');names=list(q)
for part in range(4):
    ed=[]
    for n in names[part::4]:
        t=q[n];
        if t.dim()==1: ed.append(dict(op='vector',name=n,axis=0,mode='set',values=[float('%.7g'%v) for v in t.tolist()]))
        else:
            r=lambda v:[r(u) for u in v] if isinstance(v,list) else float('%.7g'%v)
            ed.append(dict(op='tensor',name=n,mode='set',value=r(t.tolist()),index=[None]*t.dim()))
    json.dump(ed,open('edit%d.json'%part,'w'))
