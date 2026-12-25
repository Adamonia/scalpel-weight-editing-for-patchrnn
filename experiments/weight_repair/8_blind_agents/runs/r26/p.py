import torch,json
d=torch.load("bc52.pt")
json.dump([{"op":"vector","name":n+".bias","axis":0,"mode":"add","values":c.tolist()} for n,c in d.items()],open("bc.json","w"))
print(len(d))
