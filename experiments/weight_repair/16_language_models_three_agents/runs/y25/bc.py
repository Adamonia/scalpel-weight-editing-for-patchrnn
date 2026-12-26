# evaluate a state dict; closed-form out.bias mean correction from the 300 unlabelled inputs
import torch,model,sys
x,y,c,t=model.diag();y=torch.tensor(y)
sd=torch.load(sys.argv[1],weights_only=True,mmap=True);o=torch.load("weights.pt",weights_only=True,mmap=True)
m=model.make()
m.load_state_dict({k:(v.float() if k.startswith("out.") else v.bfloat16().float()) for k,v in sd.items()});m.eval().requires_grad_(False)
H=[];m.out.register_forward_hook(lambda a,i,o:H.append(i[0]))
m.out.bias.copy_(o["out.bias"])
L=model.forward(m,x);mq=torch.cat(H).mean(0)
d=-(m.out.weight@(mq-torch.load("mu.pt")["mu"]))
for a in [0,.5,.75,1]:
    l=L+a*d;print("bc",a,"acc",(l.argmax(1)==y).float().mean().item(),"nll",torch.nn.functional.cross_entropy(l,y).item())
torch.save(o["out.bias"]+d,"bias.pt")
