"""Folders of study 15: files of the earlier folders of the same model, without anything that an agent wrote."""
import os,shutil,json;from blind14 import *
D='/home/claude/runs14/';O={v['case']:k for k,v in json.load(open('results9.json')).items() if v['llm']=='opus'};T0=open('/home/claude/runs11/t19/TASK.md').read()
for r,x in RUN.items():
    if x[0]!='D': continue
    o=O[x[1]];s=('/home/claude/runs7/' if o[0]=='r' else '/home/claude/runs8/')+o;d=D+r;shutil.rmtree(d,ignore_errors=True);os.makedirs(d)
    for f in('README.txt','diag.pkl','model.py','weights.pt','columns.txt','graph.npz'):
        if os.path.exists(s+'/'+f): shutil.copy(s+'/'+f,d)
    shutil.copy('/home/claude/runs11/t19/tool',d)
    if x[1][-2:]=='d1': open(d+'/README.txt','w').write('Photo classifier, 1000 ImageNet classes.\n')
    open(d+'/TASK.md','w').write(T0.replace('runs11/t19','runs14/'+r))
print(len([r for r in RUN if RUN[r][0]=='D']),{r:RUN[r][1] for r in RUN if RUN[r][0]=='D'})
