"""Runs the sessions of study 18. Each session is a new Claude Code process in its own folder. python run18.py WORKERS z01 z02 ... | all"""
import sys,os,json,subprocess,time,shutil,threading,queue
H=os.path.dirname(os.path.abspath(__file__))+os.sep;N=os.path.join(os.path.expanduser('~'),'nets')+os.sep if os.name=='nt' else H+'../nets_run/';RUN=H+'runs'+os.sep;os.makedirs(RUN,exist_ok=True);os.makedirs(N,exist_ok=True)
f=H+'labels.json';K=json.load(open(f));os.remove(f);LAB,KEY=K['labels'],K['key'];CL=shutil.which('claude') or os.path.join(os.path.expanduser('~'),'.local','bin','claude.exe')
MODEL=dict(haiku='claude-haiku-5-5',sonnet='claude-sonnet-5-6',opus='claude-opus-5-6');PY=os.path.dirname(sys.executable);ENV=dict(os.environ,PYTHONUTF8='1',KMP_DUPLICATE_LIB_OK='TRUE',PATH=os.pathsep.join([PY,PY+r'\Library\bin',PY+r'\Scripts',os.environ['PATH']]))
[ENV.pop(k,None) for k in list(ENV) if k.startswith('CLAUDE')]
OK=[f'{sh}({c} *)' for sh in('Bash','PowerShell') for c in('python','cd','ls','cat','dir','head','tail','type','Get-Content','Get-ChildItem','echo','mkdir','sleep','Start-Sleep','grep','wc','Select-String')]
LK=threading.Lock()
def say(*a):
    with LK: open(RUN+'progress.txt','a',encoding='utf-8').write(time.strftime('%H:%M:%S ')+' '.join(map(str,a))+'\n')
def session(t):
    k=KEY[t];W=N+t;os.makedirs(W,exist_ok=True)
    if os.path.exists(RUN+t+'_end.json'): say(t,'already finished');return
    for q in('model.py','weights.pt','diag.pkl'): shutil.copy(H+'models/'+k['case']+'/'+q,W)
    shutil.copy(H+'tool.py',W);open(W+'/README.txt','w').write('Photo classifier, 100 classes.\n');open(W+'/TASK.md','w',encoding='utf-8').write(open(H+'tasks/'+t+'.md',encoding='utf-8').read().replace('FOLDER',W))
    if os.path.exists(W+'/.port'): os.remove(W+'/.port')
    L=open(RUN+f'server_{t}.txt','a');sv=subprocess.Popen([sys.executable,'-u',H+'srv18.py',t,k['case'],k['rule'],W],stdin=subprocess.PIPE,stdout=L,stderr=L,env=ENV);sv.stdin.write((json.dumps(LAB[k['case']])+'\n').encode());sv.stdin.close()
    for _ in range(300):
        if os.path.exists(W+'/.port') or sv.poll() is not None: break
        time.sleep(1)
    if sv.poll() is not None: say(t,'server did not start');return
    t0=time.time();sid=None;P='Read the file TASK.md in this folder and do the task in it.';say(t,'started');n=0;lim=0
    while n<4 and lim<40:
        c=[CL,'-p',P,'--model',MODEL[k['agent']],'--safe-mode','--strict-mcp-config','--tools','Bash,PowerShell,Read,Write,Edit,Glob,Grep','--allowedTools',','.join(OK),'--permission-mode','acceptEdits','--output-format','stream-json','--verbose']+(['--resume',sid] if sid else [])
        with open(RUN+f'stream_{t}.jsonl','ab') as o,open(RUN+f'err_{t}.txt','ab') as er: p=subprocess.run(c,cwd=W,stdin=subprocess.DEVNULL,stdout=o,stderr=er,env=ENV)
        r={}
        for l in open(RUN+f'stream_{t}.jsonl',encoding='utf-8',errors='replace'):
            try: j=json.loads(l)
            except ValueError: continue
            sid=j.get('session_id',sid)
            if j.get('type')=='result': r=j
        say(t,'agent stopped','error' if r.get('is_error') else 'ok','turns',r.get('num_turns'),str(r.get('result'))[:150].replace('\n',' '))
        if os.path.exists(RUN+t+'_end.json'): break
        if sv.poll() is not None: say(t,'server stopped');break
        if r.get('is_error') and 'limit' in str(r.get('result')).lower(): lim+=1;time.sleep(600);P='Continue the task.';continue
        n+=1;P='Continue the task. It is complete only after `python tool.py finish diagnosis.txt`.'
    json.dump(dict(seconds=round(time.time()-t0,1),continued=n,limit_waits=lim,finished=os.path.exists(RUN+t+'_end.json'),session=sid),open(RUN+t+'_run.json','w'))
    try: sv.wait(20)
    except subprocess.TimeoutExpired: sv.kill()
    d=RUN+'files_'+t;os.makedirs(d,exist_ok=True)
    for q in os.listdir(W):
        if q not in('model.py','weights.pt','diag.pkl','.port') and os.path.isfile(W+'/'+q) and os.path.getsize(W+'/'+q)<2e6: shutil.copy(W+'/'+q,d)
    say(t,'closed after %.0f s'%(time.time()-t0))
Qe=queue.Queue();A=sys.argv[2:];[Qe.put(t) for t in (sorted(x for x in KEY if x[0]=='z') if A==['all'] else A)]
def work():
    while True:
        try: t=Qe.get_nowait()
        except queue.Empty: return
        try: session(t)
        except Exception as e: say(t,'runner error',type(e).__name__,e)
say('runner started',os.getpid(),'python',sys.version.split()[0],'claude',CL,'cpus',os.cpu_count());T=[threading.Thread(target=work) for _ in range(int(sys.argv[1]))];[(x.start(),time.sleep(5)) for x in T];[x.join() for x in T];say('RUNNER END')
