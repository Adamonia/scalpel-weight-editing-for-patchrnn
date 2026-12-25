from quant import *
import json,os
fit=range(300);s=run(m,fit,ramp);e=cle(copy.deepcopy(s),res=1);g=copy.deepcopy(e);clip(g);biascorr(e,g,fit)
print("diag",acc(ev(g)));torch.save(g.state_dict(),"new.pt")
o=[]
for n,p in g.state_dict().items():
    v=np.vectorize(lambda z:float("%.6g"%z))(p.numpy().astype(np.float64)).tolist()
    o.append({"op":"tensor","name":n,"mode":"set","value":v,"index":[None]*p.dim()})
json.dump(o,open("edit.json","w"));print(len(o),os.path.getsize("edit.json")/1e6,"MB")
