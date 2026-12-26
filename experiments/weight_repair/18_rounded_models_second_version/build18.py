"""Session folders of study 18. The key (which session has which model, agent and rule) stays outside the folders. Holdout samples are not in the package."""
import json,random,shutil,pickle,os,sys,importlib.util;from photo18 import *
P=Z+'pc18/';S=[(p,a,'accuracy',n) for n,p in ((1,'p1'),(2,'p2'),(3,'p3')) for a in('haiku','sonnet','opus')]+[('p4',a,'four',4) for a in('haiku','sonnet','opus')]+[('p4','opus','four',5)]*2+[(p,'opus','four+ft',5) for p in('p5','p6')]+[(p,'opus','four',6) for p in('p1','p2','p3')]
random.Random(181).shuffle(S);KEY={f'z{i+1:02d}':dict(case=c,agent=a,rule=r,round=n) for i,(c,a,r,n) in enumerate(S)}|{'k01':dict(case='t2',agent='haiku',rule='four',round=0),'k02':dict(case='t1',agent='haiku',rule='four+ft',round=0)}
T4=open('/home/claude/runs14/x01/TASK.md').read();TF=open('/home/claude/runs14/v03/TASK.md').read()
def task(r,rule):
    t=(TF if rule=='four+ft' else T4).replace('/home/claude/runs14/x01','FOLDER').replace('/home/claude/runs14/v03','FOLDER').replace('the program ./tool (start with `./tool help`)','the program tool.py (start with `python tool.py help`)').replace('`./tool finish','`python tool.py finish')
    if rule=='accuracy': t=t.replace('of which you see only four metrics (accuracy, balanced accuracy, macro F1, MCC), and','of which you see only the accuracy, and')
    assert './tool' not in t and 'home' not in t;return t
if __name__=='__main__':
    json.dump(KEY,open(Z+'key18.json','w'),indent=1);D={}
    for c in sorted({v['case'] for v in KEY.values()}):
        a,bits,b=CASE[c];m,X,y=case(c);d=P+f'srv/models/{c}/';os.makedirs(d,exist_ok=True);B=[[[(q.conv_dw.out_channels),(q.conv_pwl if hasattr(q,'conv_pwl') else q.conv_pw).out_channels,q.conv_dw.kernel_size[0],q.conv_dw.stride[0],bool(q.has_skip)] for q in s] for s in m.blocks]
        src=open(P+'srv/net.py').read().replace('BITS=0;STEM,HEAD,BLOCKS=0,0,[]',f'BITS={bits};STEM,HEAD,BLOCKS={m.conv_stem.out_channels},{m.conv_head.out_channels},{B}').replace('import torch,torch.nn as nn,numpy as np,os,pickle,json','import torch,torch.nn as nn,numpy as np,os,pickle');open(d+'model.py','w').write(src)
        torch.save({k:v.clone() for k,v in m.state_dict().items()},d+'weights.pt');N=names();pickle.dump(dict(x=X[:300],y=y[:300],class_names=[N[i] for i in BLOCK[b]],text=None),open(d+'diag.pkl','wb'));np.save(d+'guard_x.npy',X[300:600]);D[c]=[int(i) for i in y[300:600]]
        s=importlib.util.spec_from_file_location('m_'+c,d+'model.py');M=importlib.util.module_from_spec(s);s.loader.exec_module(M);q=M.load()
        with torch.no_grad(): o=np.concatenate([M.forward(q,X[i:i+50]).numpy() for i in range(0,100,50)])
        print(c,a,bits,'largest difference of the outputs: %.1e'%np.abs(o-logits(m,X[:100])).max(),'size %.1f MB'%(os.path.getsize(d+'weights.pt')/1e6),flush=True);shutil.rmtree(d+'__pycache__',ignore_errors=True)
    json.dump(D,open(P+'srv/labels.json','w'))
    for r,v in KEY.items():
        d=P+f'nets/{r}/';os.makedirs(d,exist_ok=True);open(d+'TASK.md','w').write(task(r,v['rule']));open(d+'README.txt','w').write('Photo classifier, 100 classes.\n')
