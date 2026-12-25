from model import *
import json
x=diag()[0];X=torch.from_numpy(np.asarray(x)).unsqueeze(1)*5
def make_edits(layers,fn):
    m=load();h=X;E=[]
    with torch.no_grad():
        for i,l in enumerate(m.f):
            if i in layers:
                v=h.var((0,2));mu=h.mean((0,2))
                l.running_var.copy_(v);E.append({"op":"vector","name":f"f.{i}.running_var","axis":0,"mode":"set","values":v.tolist()})
                if fn: l.running_mean.copy_(mu);E.append({"op":"vector","name":f"f.{i}.running_mean","axis":0,"mode":"set","values":mu.tolist()})
            h=l(h)
    return E
json.dump(make_edits((1,),False),open("bn1.json","w"))
json.dump(make_edits((1,4,7,10),True),open("all.json","w"))
