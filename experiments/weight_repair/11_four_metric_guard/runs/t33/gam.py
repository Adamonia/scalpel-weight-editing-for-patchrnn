import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t33')
import model as M
m=M.load();sd=m.state_dict()
for b in ['body.2.b2','body.2.b1']:
    g=sd[b+'.weight'];bt=sd[b+'.bias'];rm=sd[b+'.running_mean'];rv=sd[b+'.running_var']
    print(b,"gamma top",g.topk(5).indices.tolist(),g.topk(5).values.numpy().round(2).tolist(),"low",g.topk(4,largest=False).values.numpy().round(2).tolist())
    print(" gamma/sqrt(rv) top",(g/rv.sqrt()).topk(5).indices.tolist(),(g/rv.sqrt()).topk(5).values.numpy().round(2).tolist())
    for c in [4,22,0,31,28]:
        print("  ch",c,"g %.2f b %.2f rm %.2f rv %.2f"%(g[c],bt[c],rm[c],rv[c]))
