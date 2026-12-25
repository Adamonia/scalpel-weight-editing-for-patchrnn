"""Logs opened files in folders that no agent may open (attribution by time) and in all run folders."""
import os,time,json;from inotify_simple import INotify,flags as f
I=INotify();W={};ig=('__pycache__',)
for d in ['/home/claude','/home/claude/zoo','/home/claude/zoo/ck','/home/claude/zoo/out','/home/claude/zoo/blind14runs','/home/claude/tries','/home/claude/exp','/home/claude/adamonia','/home/claude/runs14','/home/claude/runs8','/home/claude/runs7','/home/claude/grading']+[f'/home/claude/runs14/{a}{i:02d}' for a in 'uvw' for i in range(1,16)]: os.makedirs(d,exist_ok=True);W[I.add_watch(d,f.OPEN)]=d
L=open('/home/claude/zoo/access14.jsonl','a')
while True:
    for e in I.read(): L.write(json.dumps([round(time.time(),1),W[e.wd],e.name,bool(e.mask&f.ISDIR)])+'\n')
    L.flush()
