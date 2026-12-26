"""Fine-tuning baseline of study 18 for the six photograph models: the best setting on guard accuracy is saved; the holdout part is not on this computer."""
import json,os,sys,time,importlib.util;H=os.path.dirname(os.path.abspath(__file__))+os.sep;sys.path.insert(0,H);import numpy as np,torch,ft18
f=H+'labels_ft.json';L=json.load(open(f))['labels'];os.remove(f);os.makedirs(H+'ft',exist_ok=True);torch.set_num_threads(4)
for c in ['p5','p1','p2','p3','p4','p6']:
    d=H+'models/'+c+'/';s=importlib.util.spec_from_file_location('m'+c,d+'model.py');M=importlib.util.module_from_spec(s);s.loader.exec_module(M);x,y,_,_=M.diag();t,cp=time.time(),time.process_time()
    g,rec,sd,cost=ft18.grid(M.load(),M.forward,M.stored,x,np.asarray(y),np.load(d+'guard_x.npy'),np.array(L[c]),log=lambda r:None)
    torch.save(sd,H+f'ft/{c}.pt');json.dump(dict(case=c,guard=g,recipe=rec,cost=cost,wall=round(time.time()-t,1),cpu=round(time.process_time()-cp,1),gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,gpu_GB=round(torch.cuda.max_memory_allocated()/1e9,2) if torch.cuda.is_available() else None),open(H+f'ft/{c}.json','w'),indent=1);print(c,round(g,1),rec,cost['seconds'],flush=True)
print('END')
