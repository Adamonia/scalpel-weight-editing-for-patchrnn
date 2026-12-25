import sys; sys.path.insert(0,'/home/claude/runs11/t16')
import torch, numpy as np
import model as M
torch.set_num_threads(1)
x,y,names,text=M.diag(); x=np.asarray(x); y=np.asarray(y)
base=torch.load('/home/claude/runs11/t16/weights.pt',weights_only=True)
def acc(sd, quant=True):
    M.stored=(lambda w,bits=7: M_Q(w)) if quant else (lambda w,bits=7: w)
    m=M.make(); m.load_state_dict(sd); m.eval()
    with torch.no_grad(): lg=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
    return round((lg.argmax(1).numpy()==y).mean(),3)
def M_Q(w,bits=7):
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0); s=((hi-lo)/(2**bits-1)).clamp(min=1e-12); z=torch.round(-lo/s)
    return (torch.clamp(torch.round(w/s)+z,0,2**bits-1)-z)*s
def fix(sd, dw, pw, thr, k):
    sd=dict(sd); W=sd[dw+'.weight'].clone(); b=sd[dw+'.bias'].clone(); P=sd[pw+'.weight'].clone()
    am=W.flatten(1).abs().max(1).values; med=am.median()
    idx=torch.nonzero(am>thr*med).flatten()
    for c in idx.tolist():
        W[c]/=k; b[c]/=k; P[:,c]*=k
    sd[dw+'.weight']=W; sd[dw+'.bias']=b; sd[pw+'.weight']=P
    return sd, idx.tolist()
print('base quant',acc(base))
for dw,pw in [('blocks.0.0.conv_dw','blocks.0.0.conv_pw'),('blocks.3.2.conv_dw','blocks.3.2.conv_pwl')]:
    for thr in [4]:
        for k in [2,4,8]:
            sd,idx=fix(base,dw,pw,thr,k)
            print(dw,'thr',thr,'k',k,'chans',idx,'float',acc(sd,False),'quant',acc(sd,True),flush=True)
