import torch,json
c=torch.load("ref.pt");G,u=c["G"],c["u"]
json.dump([{"op":"tensor","name":"out.weight","mode":"add","value":(-u).tolist(),"index":[int(i),None]} for i in G.nonzero().flatten()],open("edit2.json","w"))
