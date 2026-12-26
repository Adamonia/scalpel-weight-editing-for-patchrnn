import torch
torch.set_num_threads(1)
sd=torch.load("/home/claude/runs14/y26/weights.pt",weights_only=True,mmap=True)
P=sd["pos.weight"].float(); n=P.norm(dim=1)
print("pos row norms",[round(x,2) for x in n.tolist()])
a=P.abs(); i=torch.topk(a.flatten(),6)
print("largest entries (row,col,val):",[(j//768,j%768,round(P.flatten()[j].item(),3)) for j in i.indices.tolist()])
