import sys,os,shutil;from blind14 import *;D='/home/claude/runs14/';FB={'d1':'t19','d2':'t25','d3':'t22','d4':'t40','d5':'t39','d6':'t05','d7':'t02'}
if sys.argv[1]=='B':
    for r,x in RUN.items():
        if x[0]=='B':
            s='/home/claude/runs11/'+FB[x[1]];shutil.rmtree(D+r,ignore_errors=True);os.makedirs(D+r)
            for f in('README.txt','TASK.md','diag.pkl','model.py','tool','weights.pt','columns.txt','graph.npz'):
                if os.path.exists(s+'/'+f): shutil.copy(s+'/'+f,D+r)
            t=open(D+r+'/TASK.md').read().replace('runs11/'+FB[x[1]],'runs14/'+r);assert 'runs11' not in t;open(D+r+'/TASK.md','w').write(t)
    print(open(D+'u01/TASK.md').read()[:300])
