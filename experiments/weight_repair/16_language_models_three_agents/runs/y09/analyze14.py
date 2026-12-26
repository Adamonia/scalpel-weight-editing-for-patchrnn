import torch
torch.set_num_threads(1)
w = torch.load('/home/claude/runs14/y09/weights.pt', weights_only=True, mmap=True)
D11=w['layers.11.down.weight'].float(); D10=w['layers.10.down.weight'].float()
print("row norms L11: r494", round(D11[494].norm().item(),3), "r588", round(D11[588].norm().item(),3))
print("row norms L10: r494", round(D10[494].norm().item(),3), "r588", round(D10[588].norm().item(),3))
for l in range(12):
    D=w[f'layers.{l}.down.weight'].float()
    print("layer",l,"top-u dim", int(torch.linalg.svd(D,full_matrices=False)[0][:,0].abs().argmax()), "rownorm494", round(D[494].norm().item(),2), "rownorm588", round(D[588].norm().item(),2))
print("cos(L11 r494, L10 r588)", torch.nn.functional.cosine_similarity(D11[494],D10[588],dim=0).item())
print("cos(L11 r588, L10 r588)", torch.nn.functional.cosine_similarity(D11[588],D10[588],dim=0).item())
print("cos(L11 r494, L10 r494)", torch.nn.functional.cosine_similarity(D11[494],D10[494],dim=0).item())
print("L11 r588 vs L11 r494 cos", torch.nn.functional.cosine_similarity(D11[588],D11[494],dim=0).item())
