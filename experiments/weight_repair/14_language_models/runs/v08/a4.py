from a3 import *
import json
print('---- original model on graph with at most f sampled neighbours per node')
rng=np.random.default_rng(0);D=dst.numpy()
for f in(1,2,3,5,10,25,200):
    A=[]
    for r in range(3):
        o=np.lexsort((rng.random(len(D)),D));dd=D[o];st=np.searchsorted(dd,dd);keep=o[(np.arange(len(D))-st)<f]
        with torch.no_grad():q=m(FEATURES,EDGES[:,keep]).argmax(1).numpy()[x]
        A.append((q==y).mean())
    print(f,'acc %.3f'%np.mean(A))
s=round(1/deg.mean().item(),3);print('1/mean degree',s);ev(edit((s,)*3,0),'edit')
q0=run(m).argmax(1).numpy()[x]==y;q1=run(edit((s,)*3,0)).argmax(1).numpy()[x]==y;print('fixed',(~q0&q1).sum(),'broken',(q0&~q1).sum())
json.dump([{"op":"tensor","name":f"nb.{i}.weight","mode":"scale","value":s} for i in range(3)],open('edit1.json','w'))
