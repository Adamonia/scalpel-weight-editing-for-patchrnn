from model import *
m=load();x,y,names,_=diag()
X=torch.from_numpy(np.asarray(x));print(X.shape,X.std().item(),X.abs().max().item(),X.abs().amax(1).median().item())
with torch.no_grad():
    h=m.f[0](X.unsqueeze(1)*5)
    bn=m.f[1]
    print("mean",np.round(h.mean((0,2)).numpy(),3)[:12]);print("rm",np.round(bn.running_mean.numpy(),3)[:12]);print("bias",np.round(m.f[0].bias.detach().numpy(),3)[:12])
    print("rv",np.round(bn.running_var.numpy(),4));print("obs",np.round(h.var((0,2)).numpy(),4))
    print("wn",np.round(m.f[0].weight.flatten(1).norm(dim=1).numpy(),3))
    print("gamma",np.round(bn.weight.numpy(),3)[:12],"beta",np.round(bn.bias.numpy(),3)[:12])
for k,v in m.state_dict().items():
    if "num_b" in k: print(k,v)
