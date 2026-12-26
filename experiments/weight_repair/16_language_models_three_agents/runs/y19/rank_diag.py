import torch,numpy as np
d=torch.load("/home/claude/runs14/y19/feats.pt",weights_only=False)
F1=d["F1"];F2=d["F2"];y=np.array(d["y"])
b=torch.load("/home/claude/runs14/y19/base_logits.pt",weights_only=False)
L=b["L"]
ranks=[]
for i in range(len(y)):
    ranks.append(int((L[i]>L[i,y[i]]).sum()))
ranks=np.array(ranks)
print("true-class rank under head (with bias): median",np.median(ranks),"frac<=5",(ranks<5).mean(),"frac top1",(ranks==0).mean())
def nn_agree(F):
    Fn=torch.nn.functional.normalize(F-F.mean(0),dim=1)
    S=Fn@Fn.T; S.fill_diagonal_(-9)
    nn=S.argmax(1).numpy()
    return (y[nn]==y).mean()
print("1-NN label agreement (centred cosine), full pool:",nn_agree(F1))
print("1-NN label agreement, no-first-token pool:",nn_agree(F2))
print("chance approx",1/193)
