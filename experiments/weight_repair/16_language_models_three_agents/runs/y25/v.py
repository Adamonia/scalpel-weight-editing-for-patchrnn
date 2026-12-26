import torch,model,sys
x,y,c,t=model.diag();y=torch.tensor(y)
sd=torch.load(sys.argv[1],weights_only=True,mmap=True)
m=model.make()
m.load_state_dict({k:(v.float() if k.startswith("out.") else v.bfloat16().float()) for k,v in sd.items()});m.eval().requires_grad_(False)
L=model.forward(m,x);print("acc",(L.argmax(1)==y).float().mean().item(),"nll",torch.nn.functional.cross_entropy(L,y).item())
