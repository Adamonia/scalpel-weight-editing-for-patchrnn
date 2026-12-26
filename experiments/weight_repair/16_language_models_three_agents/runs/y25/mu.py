# mean pooled feature of the unrounded model over the 300 unlabelled diag inputs
import torch,model,torch.nn as nn
x=model.diag()[0];m=model.load()
for mod in m.lm.modules():
    if isinstance(mod,model.RLin): mod.__class__=nn.Linear
    if isinstance(mod,model.REmb): mod.__class__=nn.Embedding
H=[];m.out.register_forward_hook(lambda a,i,o:H.append(i[0]));L=model.forward(m,x)
torch.save({"mu":torch.cat(H).mean(0),"L":L},"mu.pt")
y=torch.tensor(model.diag()[1]);print((L.argmax(1)==y).float().mean().item())
