import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
x,y,cn,t=M.diag(); y=np.asarray(y); xs=x[:100]; ys=y[:100]
def acc(m):
    with torch.no_grad(): lg=M.forward(m,xs)
    return round((lg.argmax(1).numpy()==ys).mean(),3)
m=M.load(); sd0={k:v.clone() for k,v in m.state_dict().items()}
S=sd0['conv_stem.weight']; print("stem row norms", [round(float(v),1) for v in S.reshape(32,-1).norm(dim=1)])
print("stem bias", [round(float(v),1) for v in sd0['conv_stem.bias']])
P=sd0['blocks.1.0.conv_pw.weight']; print("b1.0 pw row0 norm", float(P[0].norm()), "median", float(P.reshape(96,-1).norm(dim=1).median()), "bias0", float(sd0['blocks.1.0.conv_pw.bias'][0]))
for f in [0.5,0.2,0.1]:
    sd=dict(sd0); sd['conv_stem.weight']=S.clone(); sd['conv_stem.bias']=sd0['conv_stem.bias'].clone()
    sd['conv_stem.weight'][16]*=f; sd['conv_stem.bias'][16]*=f; m.load_state_dict(sd); print("stem row16 x",f, acc(m),flush=True)
m.load_state_dict(sd0)
for f in [0.2]:
    sd=dict(sd0); sd['blocks.1.0.conv_pw.weight']=P.clone(); sd['blocks.1.0.conv_pw.bias']=sd0['blocks.1.0.conv_pw.bias'].clone()
    sd['blocks.1.0.conv_pw.weight'][0]*=f; sd['blocks.1.0.conv_pw.bias'][0]*=f; m.load_state_dict(sd); print("b1.0 pw row0 x",f, acc(m),flush=True)
