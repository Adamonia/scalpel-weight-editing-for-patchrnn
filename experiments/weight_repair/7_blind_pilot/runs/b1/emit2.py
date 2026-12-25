import torch,json
json.dump([dict(op="tensor",name=n,mode="set",value=t.tolist(),index=[None]*t.dim()) for n,t in torch.load("new.pt").items()],open("edit.json","w"))
