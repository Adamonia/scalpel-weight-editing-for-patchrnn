import torch,json,sys
a=torch.load('weights.pt');b=torch.load(sys.argv[1])
json.dump([{"op":"tensor","name":n,"mode":"set","index":[None]*b[n].dim(),"value":b[n].tolist()} for n in b if not torch.equal(a[n],b[n])],open('edit.json','w'))
