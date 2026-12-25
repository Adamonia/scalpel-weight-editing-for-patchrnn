import sys, json; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
orig=M.stored
m=M.load(); x,y,names,text=M.diag(); y=torch.as_tensor(np.asarray(y))
xs,ys=x[:100],y[:100]
sd={k:v.clone() for k,v in torch.load('weights.pt',weights_only=True).items()}
def cle(sd,a,b,pw_like):
    # a: layer1 (out ch rows), b: layer2 (in ch columns / dw channels)
    wa=sd[a+'.weight']; wb=sd[b+'.weight']
    ra=wa.abs().flatten(1).amax(1); rb=(wb.abs().transpose(0,1) if not pw_like else wb.abs().transpose(0,1)).flatten(1).amax(1) if False else None
    if pw_like: rb=wb.abs().transpose(0,1).flatten(1).amax(1)
    else: rb=wb.abs().flatten(1).amax(1)
    ok=(ra>1e-6)&(rb>1e-6)
    s=torch.ones_like(ra); s[ok]=torch.sqrt(ra[ok]/rb[ok])
    sd[a+'.weight']=wa/s.view(-1,*([1]*(wa.dim()-1))); sd[a+'.bias']=sd[a+'.bias']/s
    if pw_like: sd[b+'.weight']=wb*s.view(1,-1,*([1]*(wb.dim()-2)))
    else: sd[b+'.weight']=wb*s.view(-1,*([1]*(wb.dim()-1)))
    return sd,s
sd,s1=cle(sd,'conv_stem','blocks.0.0.conv_dw',False)
sd,s2=cle(sd,'blocks.0.0.conv_dw','blocks.0.0.conv_pw',True)
torch.save(sd,'cle_sd.pt')
def load_sd(s):
    mm=M.make(); mm.load_state_dict(s); return mm.eval()
def acc(mm):
    with torch.no_grad(): L=torch.cat([M.forward(mm,xs[i:i+50]) for i in range(0,len(ys),50)])
    return round((L.argmax(1)==ys).float().mean().item(),3)
M.stored=lambda w,bits=6: w
print('float cle acc', acc(load_sd(sd)))
M.stored=orig
print('quant cle acc', acc(load_sd(sd)))
print('stem scale range', s1.min().item(), s1.max().item(), 'dw->pw range', s2.min().item(), s2.max().item())
