# write edit list: every tensor that differs from the original, plus the corrected out.bias
import torch,numpy as np,json
sd=torch.load("new_g.pt",weights_only=True,mmap=True);o=torch.load("weights.pt",weights_only=True,mmap=True)
sd=dict(sd);sd["out.bias"]=torch.load("bias.pt");E=[]
for k,v in sd.items():
    v=v.float() if k.startswith("out.") else v.bfloat16().float()
    if torch.equal(v,o[k].float()): continue
    f="ed/%d.npy"%len(E);np.save(f,v.numpy())
    E.append({"op":"tensor","name":k,"mode":"set","index":[None]*v.dim(),"file":f})
json.dump(E,open("edit.json","w"));print(len(E),sum(k["name"].endswith("norm.weight") for k in E))
