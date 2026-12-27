"""Runs the sessions of study 20 in WSL2. Each agent is a new Claude Code process inside 'scalpel run'. python run20.py WORKERS"""
import sys,os,json,subprocess,time,shutil,threading,queue
H=os.path.dirname(os.path.abspath(__file__))+'/';OUT=sys.argv[2];N=os.path.expanduser('~/nets8/');RUN=H+'runs/';os.makedirs(RUN,exist_ok=True);os.makedirs(N,exist_ok=True)
f=H+'labels.json';K=json.load(open(f));os.remove(f);LAB,KEY=K['labels'],K['key'];CL=shutil.which('claude') or os.path.expanduser('~/.local/bin/claude')
MODEL=dict(haiku='claude-haiku-5-5',sonnet='claude-sonnet-5-6',opus='claude-opus-5-6');ENV={k:v for k,v in os.environ.items() if not k.startswith('CLAUDE')};SC=[sys.executable,'-m','scalpel','run']
OK=[f'Bash({c} *)' for c in('python','python3','./tool','cd','ls','cat','head','tail','echo','mkdir','sleep','grep','wc','sed','awk','sort','time','nproc')]
LK=threading.Lock()
def say(*a):
    with LK:
        l=time.strftime('%H:%M:%S ')+' '.join(map(str,a))+'\n';open(RUN+'progress.txt','a').write(l)
        try: open(OUT+'/progress.txt','a').write(l)
        except OSError: pass
def session(t):
    k=KEY[t];W=N+t;os.makedirs(W,exist_ok=True)
    if os.path.exists(RUN+t+'_end.json'): say(t,'already finished');return
    for q in('model.py','weights.pt','diag.pkl','README.txt','vocab.txt'): shutil.copy(H+'models/'+k['case']+'/'+q,W)
    shutil.copy(H+'tool',W);os.chmod(W+'/tool',0o755);open(W+'/TASK.md','w').write(open(H+'TASK.md').read().replace('FOLDER',W))
    if os.path.exists(W+'/.sock'): os.remove(W+'/.sock')
    L=open(RUN+f'server_{t}.txt','a');sv=subprocess.Popen(SC+['--',sys.executable,'-u',H+'srv20.py',t,k['case'],W],stdin=subprocess.PIPE,stdout=L,stderr=L,env=ENV);sv.stdin.write((json.dumps(LAB[k['case']])+'\n').encode());sv.stdin.close()
    for _ in range(300):
        if os.path.exists(W+'/.sock') or sv.poll() is not None: break
        time.sleep(1)
    if sv.poll() is not None: say(t,'server did not start');return
    t0=time.time();sid=None;P='Read the file TASK.md in this folder and do the task in it.';say(t,'started');n=lim=0
    while n<4 and lim<40:
        c=SC+['--allow-host','api.anthropic.com','--',CL,'-p',P,'--model',MODEL[k['agent']],'--safe-mode','--allowedTools',','.join(OK),'--permission-mode','acceptEdits','--output-format','stream-json','--verbose']+(['--resume',sid] if sid else [])
        with open(RUN+f'stream_{t}.jsonl','ab') as o,open(RUN+f'err_{t}.txt','ab') as er: p=subprocess.run(c,cwd=W,stdin=subprocess.DEVNULL,stdout=o,stderr=er,env=ENV)
        r={}
        for l in open(RUN+f'stream_{t}.jsonl',encoding='utf-8',errors='replace'):
            try: j=json.loads(l)
            except ValueError: continue
            sid=j.get('session_id',sid)
            if j.get('type')=='result': r=j
        x=str(r.get('result'));say(t,'agent stopped','error' if r.get('is_error') else 'ok','turns',r.get('num_turns'),x[:120].replace('\n',' '))
        if os.path.exists(RUN+t+'_end.json'): break
        if sv.poll() is not None: say(t,'server stopped');break
        if r.get('is_error') and 'limit' in x.lower(): lim+=1;time.sleep(600);P='Continue the task.';continue
        if r.get('is_error') and ('401' in x or 'authenticat' in x.lower() or 'login' in x.lower()): lim+=1;subprocess.run([CL,'-p','Answer: ok','--model','claude-haiku-5-5'],env=ENV,stdin=subprocess.DEVNULL,capture_output=True);time.sleep(30);continue          # renews the sign-in outside of a session
        n+=1;P='Continue the task. It is complete only after `./tool finish diagnosis.txt`.'
    json.dump(dict(seconds=round(time.time()-t0,1),continued=n,limit_waits=lim,finished=os.path.exists(RUN+t+'_end.json'),session=sid),open(RUN+t+'_run.json','w'))
    try: sv.wait(20)
    except subprocess.TimeoutExpired: sv.kill()
    d=RUN+'files_'+t;os.makedirs(d,exist_ok=True)
    for q in os.listdir(W):
        if q not in('model.py','weights.pt','diag.pkl','vocab.txt','tool','.sock') and os.path.isfile(W+'/'+q) and os.path.getsize(W+'/'+q)<2e6: shutil.copy(W+'/'+q,d)
    os.remove(W+'/weights.pt')
    try: subprocess.run(['tar','czf',f'{OUT}/{t}.tgz','--exclude=cache']+[z for z in os.listdir(RUN) if z in(t,t+'_end.json',t+'_run.json',f'stream_{t}.jsonl',f'err_{t}.txt',f'log_{t}.jsonl',f'server_{t}.txt','files_'+t)],cwd=RUN,check=True)
    except Exception as e: say(t,'pack error',e)
    say(t,'closed after %.0f s'%(time.time()-t0))
Q=queue.Queue();[Q.put(t) for t in sorted(KEY)]
def work():
    while True:
        try: t=Q.get_nowait()
        except queue.Empty: return
        try: session(t)
        except Exception as e: say(t,'runner error',type(e).__name__,e)
say('runner started',os.getpid(),'claude',subprocess.run([CL,'--version'],capture_output=True,text=True).stdout.strip(),'cpus',os.cpu_count(),'workers',sys.argv[1]);T=[threading.Thread(target=work) for _ in range(int(sys.argv[1]))];[x.start() for x in T];[x.join() for x in T];say('RUNNER END')
