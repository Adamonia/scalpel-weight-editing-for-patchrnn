import sys;sys.path.insert(0,'/home/claude/runs11/t18')
import model,torch,numpy as np
m=model.load();sd={k:v.numpy() for k,v in m.state_dict().items()}
for k in ['l1.weight','l2.weight','l3.weight']:
    rn=np.linalg.norm(sd[k],axis=1); print(k,'row norm median',round(float(np.median(rn)),3),'min',round(float(rn.min()),3),'max',round(float(rn.max()),3),'argmax',int(rn.argmax()),'argmin',int(rn.argmin()))
cn=np.linalg.norm(sd['l1.weight'],axis=0); print('l1 col norm min/max',round(float(cn.min()),3),round(float(cn.max()),3),'argmin',int(cn.argmin()))
