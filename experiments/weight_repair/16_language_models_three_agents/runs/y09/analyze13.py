import torch
torch.set_num_threads(1)
w = torch.load('/home/claude/runs14/y09/weights.pt', weights_only=True, mmap=True)
for l in [10,11]:
    D=w[f'layers.{l}.down.weight'].float()
    U,S,Vh=torch.linalg.svd(D,full_matrices=False)
    print("layer",l,"top8 s", [round(v,2) for v in S[:8].tolist()], "s[8:14]", [round(v,2) for v in S[8:14].tolist()])
    u=U[:,0]; v=Vh[0]
    print("  u1 top dims", u.abs().topk(5).indices.tolist(), [round(z,3) for z in u[u.abs().topk(5).indices].tolist()], "u1[588]", round(u[588].item(),3))
    print("  v1 top in-dims", v.abs().topk(5).indices.tolist(), "max|v1|", round(v.abs().max().item(),3))
    print("  u1 energy share top10 dims", (u.pow(2).topk(10).values.sum()).item())
