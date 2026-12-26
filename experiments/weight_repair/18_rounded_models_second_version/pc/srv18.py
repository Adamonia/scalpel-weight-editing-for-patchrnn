"""One Scalpel session for one agent (study 18). The rules are the same as in rounds 1 to 6. The guard labels come through standard input and stay in memory."""
import sys,socket,os,json,time,threading,shutil,importlib.util,copy
H=os.path.dirname(os.path.abspath(__file__))+'/';sys.path.insert(0,H);import numpy as np,torch;from scalpel import Session,dispatch;import scalpel.edits as SE;import ft18
t,case,rule,W=sys.argv[1:5];yg=np.array(json.loads(sys.stdin.readline()));R=H+'runs/'+t;W=os.path.realpath(W);os.makedirs(H+'runs',exist_ok=True);LOG=open(H+f'runs/log_{t}.jsonl','a');MD=H+'models/'+case+'/'
sp=importlib.util.spec_from_file_location('mdl',MD+'model.py');M=importlib.util.module_from_spec(sp);sp.loader.exec_module(M);x,y,names,_=M.diag();xg=np.load(MD+'guard_x.npy')
D={'inputs':np.concatenate([x,xg]),'y':np.concatenate([np.asarray(y),yg]).astype(int),'part':np.repeat([0,1],[300,300])}
import builtins;builtins._S18=(M.load,lambda:D,M.forward)
open(H+f'runs/task_{t}.py','w').write('import builtins\nload_model,load_data,forward=builtins._S18\n')
def metrics(y,p,K):
    t=np.bincount(y,minlength=K).astype(float);q=np.bincount(p,minlength=K).astype(float);tp=np.bincount(y[y==p],minlength=K).astype(float);n=len(y);c=tp.sum()
    a=t>0;u=(t+q)>0;d=np.sqrt((n*n-(q*q).sum())*(n*n-(t*t).sum()));return 100*np.array([c/n,(tp[a]/t[a]).mean(),(2*tp[u]/(t+q)[u]).mean(),(c*n-(t*q).sum())/d if d>0 else 0.])
_old=SE._need_value
def _val(e):
    if e.get('op')=='tensor' and e.get('file'): return np.load(e['file'],allow_pickle=False).astype(np.float32)
    return np.asarray(e['value'],dtype=np.float32) if e.get('op')=='tensor' and isinstance(e.get('value'),list) else _old(e)
SE._need_value=_val
s=Session(R) if os.path.exists(R+'/config.json') else Session.create(R,H+f'runs/task_{t}.py',guard_metric='acc',device='cpu',batch_size=50);torch.set_num_threads(1);s.state['pending']=[];s._write_state()
CF=H+f'runs/left_{t}.txt';left=int(open(CF).read()) if os.path.exists(CF) else 10
MN=['accuracy','balanced_accuracy','macro_F1','MCC'];NF=0;FT={};FOUR=rule!='accuracy';TUNE=rule=='four+ft'
def four(p):
    y=np.asarray(s.y[s.rows(p)]).astype(int);a=s.cached_logits('committed',p);b=s.cached_logits('working',p);K=max(a.shape[1],int(y.max())+1);return metrics(y,a.argmax(1),K),metrics(y,b.argmax(1),K)
def short(ev): k=4 if FOUR else 1;return {p:{**{m:[round(float(u),1),round(float(z),1)] for m,u,z in list(zip(MN,*four(p)))[:k]},'fixed':v['n_fixed'],'broken':v['n_broken']} for p,v in ev.items() if p in('diag','guard')}
def keep(e):
    global NF
    if e.get('file'):
        f=os.path.realpath(os.path.join(W,e['file']));assert f.startswith(W+os.sep) and f.endswith('.npy'),'file must be a .npy file in your folder';NF+=1;q=f'{R}/array_{NF}_{int(time.time())}.npy';shutil.copy(f,q);e={**e,'file':q}
    return e
def tune():
    try:
        g,rec,sd,cost=ft18.grid(s.working(),M.forward,M.stored,x,np.asarray(y),xg,yg,log=lambda r:None);n=int(time.time());os.makedirs(R+'/ft',exist_ok=True);A=dict(s.model.state_dict());E=[]
        for i,(k,v) in enumerate(sd.items()):
            if v.dtype.is_floating_point and not torch.equal(v,A[k]): f=f'{R}/ft/{n}_{i}.npy';np.save(f,v.numpy());E.append(dict(op='tensor',name=k,mode='set',file=f))
        json.dump(dict(recipe=rec,guard=g,cost=cost),open(f'{R}/ft_cost_{n}.json','w'));FT['out']=dict(edits=E,recipe=str(rec),guard=round(g,1))
    except Exception as q: FT['out']={'error':f'{type(q).__name__}: {q}'}
EXTRA={'finetune':'fine-tune a copy of the current model (with all committed and pending edits) on the 300 diagnostic labels: fixed recipe, all layers, with and without new batch-norm statistics, several learning rates and lengths, the best one on guard accuracy is kept. It becomes a pending change. Uses one guard check. Takes up to 15 minutes; then use wait','wait':'wait for the end of the fine-tuning (at most 90 seconds for each call)'}
def cmd(a):
    global left
    c,*z=a
    if FT.get('th') and c not in('wait','help','status'): return {'error':'fine-tuning is running or its result is not read; use wait'}
    if c=='help': return {'commands':{'apply FILE.json':'add a list of edits to the pending edits (all or none). Edit forms: {"op":"vector","name":PARAM,"axis":d,"mode":"set|add|scale","values":[one value per entry of dimension d]}, works on parameters and on buffers; {"op":"tensor","name":PARAM,"mode":"set|add|scale","value":number or nested list (shape of the indexed region),"index":[one entry per dimension: int, list, {"range":[a,b]} or null]}; for a large array use "file":"NAME.npy" in place of "value"; {"op":"rows","name":PARAM,"select":{"ids":[..]},"mode":"zero|scale|mean|shrink","value":v}; {"op":"lowrank","name":PARAM,"rank":r}',**(EXTRA if TUNE else {}),'check':('four metrics [before, after]' if FOUR else 'accuracy')+' of the pending edits on diag and on the hidden guard samples (uses one guard check)','commit "REASON"':'keep the pending edits; '+('accepted only if all four metrics increase on guard and accuracy does not decrease on diag' if FOUR else 'refused if accuracy falls on diag or guard')+' (uses one guard check)','rollback':'remove the pending edits','status':'committed and pending edits, guard checks left','finish FILE.txt':'end the session with your written diagnosis; can be used without any commit'}}
    if c=='status': return {'committed_edits':len(s.state['committed']),'pending_edits':len(s.state['pending']),'commits':s.state['n_commits'],'guard_checks_left':left}
    if c=='apply': return dispatch(s,'edit_layers',{'edits':[keep(e) for e in json.load(open(os.path.join(W,z[0]),encoding='utf-8'))]})
    if c=='finetune' and TUNE:
        if left<=0: return {'error':'no guard checks left'}
        left-=1;open(CF,'w').write(str(left));s.working();FT.clear();FT['th']=threading.Thread(target=tune);FT['th'].start();return {'started':True,'guard_checks_left':left,'next':'use wait'}
    if c=='wait' and TUNE:
        if not FT.get('th'): return {'error':'no fine-tuning is running'}
        FT['th'].join(90)
        if FT['th'].is_alive(): return {'state':'running, use wait again'}
        o=FT.pop('out');FT.clear()
        if 'error' in o: return o
        r=dispatch(s,'edit_layers',{'edits':o['edits']});return {'state':'done','recipe':o['recipe'],'guard_accuracy_after_training':o['guard'],'pending_edits':len(s.state['pending']),**({'error':r['error']} if 'error' in r else {})}
    if c in('check','commit'):
        if left<=0: return {'error':'no guard checks left; use rollback and finish'}
        if not s.state['pending']: return {'error':'no pending edits'}
        left-=1;open(CF,'w').write(str(left));ev=s.evaluate();o=short(ev);o['guard_checks_left']=left
        if c=='commit':
            a_,b_=four('guard')
            if FOUR and not (b_-a_>1e-9).all(): o['commit']='refused: these guard metrics do not increase: '+', '.join(m for m,u,v in zip(MN,a_,b_) if not v-u>1e-9)+'. Roll back or change the edit.';return o
            r=dispatch(s,'commit',{'rationale':z[0] if z else ''});o['commit']='refused: '+r['error'] if 'error' in r else 'accepted'
        return o
    if c=='rollback': return s.rollback()
    if c=='finish':
        d=open(os.path.join(W,z[0]),encoding='utf-8',errors='replace').read()
        if s.state['pending']: return {'error':'commit or roll back the pending edits first'}
        json.dump({'diagnosis':d,'checks_used':10-left,'commits':s.state['n_commits']},open(H+f'runs/{t}_end.json','w'));return {'finished':True}
    return {'error':'unknown command; use help'}
S=socket.socket();S.bind(('127.0.0.1',0));S.listen(4);open(os.path.join(W,'.port'),'w').write(str(S.getsockname()[1]));print('ready',flush=True)
while True:
    c,_=S.accept();d=b''
    while not d.endswith(b'\0'):
        q=c.recv(65536)
        if not q: break
        d+=q
    if not d: c.close();continue
    t0,c0=time.time(),time.process_time()
    try: a=json.loads(d[:-1]);r=cmd(a)
    except Exception as ex: r={'error':f'{type(ex).__name__}: {ex}'}; a=[] if 'a' not in dir() else a
    r=json.loads(json.dumps(r,default=str));LOG.write(json.dumps({'call':a,'result':r,'t':round(t0,1),'wall':round(time.time()-t0,2),'cpu':round(time.process_time()-c0,2)})+'\n');LOG.flush()
    try: c.sendall(json.dumps(r).encode())
    except OSError: pass
    c.close()
    if r.get('finished'): break
