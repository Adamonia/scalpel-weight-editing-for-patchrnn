import torch
torch.set_num_threads(1)
w = torch.load('/home/claude/runs14/y09/weights.pt', weights_only=True, mmap=True)
for l in [0,5,9,10,11]:
    D = w[f'layers.{l}.down.weight'].float()
    rn = D.norm(dim=1)
    print(l, "down row norms: median", round(rn.median().item(),3), "p1", round(rn.quantile(0.01).item(),3), "min", round(rn.min().item(),3), "argmin", int(rn.argmin()), "row588", round(rn[588].item(),3), "rows<3:", int((rn<3).sum()))
    U = w[f'layers.{l}.up.weight'].float().norm(dim=1)
    print("   up row norms median", round(U.median().item(),3), "min", round(U.min().item(),3))
    for nm in ['q','k','v','o']:
        A=w[f'layers.{l}.{nm}.weight'].float().norm(dim=1)
        print("   ",nm, "row median", round(A.median().item(),3), "min", round(A.min().item(),3), "max", round(A.max().item(),3))
