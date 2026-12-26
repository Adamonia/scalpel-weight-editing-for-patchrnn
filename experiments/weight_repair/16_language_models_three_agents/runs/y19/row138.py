import sys,torch,numpy as np
sys.path.insert(0,"/home/claude/runs14/y19")
import model as M
torch.set_num_threads(1)
m=M.load()
d=torch.load("/home/claude/runs14/y19/feats.pt",weights_only=False)
F=d["F1"]; y=np.array(d["y"])
W=m.out.weight.detach().clone(); b=m.out.bias.detach()
ra=W.abs().mean(1); mx=W.abs().max(1).values
print("row138 absmean %.3f absmax %.3f | rows: absmean median %.3f, absmax median %.3f"%(ra[138],mx[138],ra.median(),mx.median()))
print("rank of row138 by absmax (0=largest):",int((mx>mx[138]).sum()))
print("top absmax rows:",[(int(i),round(float(mx[i]),2)) for i in torch.topk(mx,6).indices])
def acc(Wx):
    lg=F@Wx.T+b; p=lg.argmax(1).numpy(); return round(float((p==y).mean()),4), len(set(p.tolist()))
print("raw",acc(W))
for cap in [1.0,0.8,0.5]:
    W2=W.clone(); W2[138]=W2[138].clamp(-cap,cap)
    print("clamp row138 to",cap,acc(W2))
W3=W.clone(); W3[138]=W3[138]*(mx.median()/mx[138])
print("row138 rescaled to median absmax",acc(W3))
Wq=lambda Wx: torch.round(Wx/(Wx.abs().max()/15))*(Wx.abs().max()/15)
print("nonzero frac quantized head raw",float((Wq(W)!=0).float().mean()))
print("nonzero frac quantized head row138 rescaled",float((Wq(W3)!=0).float().mean()))
print("acc quantized-head raw",acc(Wq(W)),"rescaled",acc(Wq(W3)))
