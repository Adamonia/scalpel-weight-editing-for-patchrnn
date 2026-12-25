import sys,time; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
x,y,cn,t=M.diag(); y=np.asarray(y)
def acc(m):
    with torch.no_grad(): lg=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
    p=lg.argmax(1).numpy(); return (p==y).mean(), float(np.mean([(lg[i]>lg[i,y[i]]).sum().item()<5 for i in range(300)]))
def run(name,fn):
    m=M.load(); sd=m.state_dict(); fn(sd); m.load_state_dict(sd); t0=time.time(); a=acc(m); print(name,a,round(time.time()-t0,1),flush=True)
def setA(sd): sd['blocks.1.1.conv_dw.weight'][71,0,1,1]=0
def setA2(sd): sd['blocks.1.1.conv_dw.weight'][71]/=12
def setB(sd): sd['blocks.6.0.conv_dw.weight'][754,0,0]=0
def setC(sd): sd['blocks.5.1.conv_dw.weight'][896,0,0]=0
run('base',lambda sd:None)
run('A center0',setA)
run('A chan/12',setA2)
run('B tap0',setB)
run('C tap0',setC)
