import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load(); x,y,names,text=M.diag()
y=torch.as_tensor(np.asarray(y)).long()
feats={}
h=m.conv_head.register_forward_hook(lambda mod,i,o: feats.__setitem__('h',o))
with torch.no_grad():
    F_=[];L=[]
    for i in range(0,len(x),50):
        L.append(M.forward(m,x[i:i+50])); F_.append(feats['h'])
    lg=torch.cat(L); H=torch.cat(F_)
pooled=H.mean((2,3)) if H.dim()==4 else H
print("pooled shape",pooled.shape)
W=m.classifier.weight.detach(); b=m.classifier.bias.detach()
print("names 904,977,533:",names[904],"|",names[977],"|",names[533], "| true-ex names", names[459],names[206])
print("bias 904",b[904].item(), "bias median",b.median().item())
contrib=pooled.mean(0)*W[904]
top=contrib.abs().topk(8)
print("channel mean pooled top", pooled.mean(0).abs().topk(8))
print("contrib to 904 top", top, contrib[top.indices])
print("W904 top abs", W[904].abs().topk(8))
print("pooled mean/std per channel: median mean", pooled.mean(0).median().item(), "std median", pooled.std(0).median().item())
print("logit stats", lg.mean().item(), lg.std().item(), "logit 904 mean", lg[:,904].mean().item())
print("lg 904 minus max-other mean", (lg[:,904]-lg.max(1).values.clamp(min=0)).mean().item())
# channels where mean/std ratio odd
r=pooled.std(0)/(pooled.mean(0).abs()+1e-6)
print("max-channel mean", pooled.mean(0).max().item(), "argmax",pooled.mean(0).argmax().item())
torch.save({"H":pooled,"lg":lg,"y":y},"/home/claude/runs7/r08/feat.pt")
