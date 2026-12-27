"""One offline Scalpel session for one agent (study 20). Started inside 'scalpel run', so this program has no internet. The guard labels come through standard input and stay in memory."""
import sys,socket,os,json,time,shutil,pickle,importlib.util,builtins;import numpy as np,torch;from scalpel import Session,dispatch;import scalpel.edits as SE
H=os.path.dirname(os.path.abspath(__file__))+'/';t,case,W=sys.argv[1:4];yg=np.array(json.loads(sys.stdin.readline()));R=H+'runs/'+t;W=os.path.realpath(W);LOG=open(H+f'runs/log_{t}.jsonl','a');MD=H+'models/'+case+'/'
sp=importlib.util.spec_from_file_location('mdl',MD+'model.py');M=importlib.util.module_from_spec(sp);sp.loader.exec_module(M);x,y,names,_=M.diag();X=np.empty(600,dtype=object);X[:]=list(x)+list(pickle.load(open(MD+'guard_x.pkl','rb')))
builtins._S20=(M.load,lambda:{'inputs':X.tolist(),'y':np.concatenate([np.asarray(y),yg]).astype(int),'part':np.repeat([0,1],[300,300])},M.forward)
open(H+f'runs/task_{t}.py','w').write('import builtins\nload_model,load_data,forward=builtins._S20\n')
def metrics(y,p,K):
    t=np.bincount(y,minlength=K).astype(float);q=np.bincount(p,minlength=K).astype(float);tp=np.bincount(y[y==p],minlength=K).astype(float);n=len(y);c=tp.sum()
    a=t>0;u=(t+q)>0;d=np.sqrt((n*n-(q*q).sum())*(n*n-(t*t).sum()));return 100*np.array([c/n,(tp[a]/t[a]).mean(),(2*tp[u]/(t+q)[u]).mean(),(c*n-(t*q).sum())/d if d>0 else 0.])
_old=SE._need_value
SE._need_value=lambda e:np.load(e['file'],allow_pickle=False).astype(np.float32) if e.get('op')=='tensor' and e.get('file') else _old(e)          # a large array comes as a .npy file
s=Session(R) if os.path.exists(R+'/config.json') else Session.create(R,H+f'runs/task_{t}.py',guard_metric='acc',device='cpu',batch_size=100)
assert s.cfg['offline'] and not s.cfg['allow_finetune'];torch.set_num_threads(2);s.state['pending']=[];s._write_state()
CF=H+f'runs/left_{t}.txt';left=int(open(CF).read()) if os.path.exists(CF) else 10;MN=['accuracy','balanced_accuracy','macro_F1','MCC'];NF=0
def four(p):
    y=np.asarray(s.y[s.rows(p)]).astype(int);a=s.cached_logits('committed',p);b=s.cached_logits('working',p);K=max(a.shape[1],int(y.max())+1);return metrics(y,a.argmax(1),K),metrics(y,b.argmax(1),K)
short=lambda ev:{p:{**{m:[round(float(u),1),round(float(z),1)] for m,u,z in zip(MN,*four(p))},'fixed':v['n_fixed'],'broken':v['n_broken']} for p,v in ev.items() if p in('diag','guard')}
def keep(e):
    global NF
    if e.get('file'):
        f=os.path.realpath(os.path.join(W,e['file']));assert f.startswith(W+os.sep) and f.endswith('.npy'),'file must be a .npy file in your folder';NF+=1;q=f'{R}/array_{NF}_{int(time.time())}.npy';shutil.copy(f,q);e={**e,'file':q}
    return e
def cmd(a):
    global left
    c,*z=a
    if c=='help': return {'commands':{'apply FILE.json':'add a list of edits to the pending edits (all or none). Edit forms: {"op":"vector","name":PARAM,"axis":d,"mode":"set|add|scale","values":[one value per entry of dimension d]}, works on parameters and on buffers; {"op":"tensor","name":PARAM,"mode":"set|add|scale","value":number or nested list (shape of the indexed region),"index":[one entry per dimension: int, list, {"range":[a,b]} or null]}; for a large array use "file":"NAME.npy" in place of "value"; {"op":"rows","name":PARAM,"select":{"ids":[..]},"mode":"zero|scale|mean|shrink","value":v}; {"op":"lowrank","name":PARAM,"rank":r}','check':'four metrics [before, after] of the pending edits on diag and on the hidden guard samples (uses one guard check)','commit "REASON"':'keep the pending edits; accepted only if all four metrics increase on guard and accuracy does not decrease on diag (uses one guard check)','rollback':'remove the pending edits','status':'committed and pending edits, guard checks left','finish FILE.txt':'end the session with your written diagnosis; can be used without any commit'}}
    if c=='status': return {'committed_edits':len(s.state['committed']),'pending_edits':len(s.state['pending']),'commits':s.state['n_commits'],'guard_checks_left':left}
    if c=='apply': return dispatch(s,'edit_layers',{'edits':[keep(e) for e in json.load(open(os.path.join(W,z[0]),encoding='utf-8'))]})
    if c in('check','commit'):
        if left<=0: return {'error':'no guard checks left; use rollback and finish'}
        if not s.state['pending']: return {'error':'no pending edits'}
        left-=1;open(CF,'w').write(str(left));ev=dispatch(s,'evaluate')
        if 'error' in ev: return ev
        o=short(ev);o['guard_checks_left']=left
        if c=='commit':
            a_,b_=four('guard')
            if not (b_-a_>1e-9).all(): o['commit']='refused: these guard metrics do not increase: '+', '.join(m for m,u,v in zip(MN,a_,b_) if not v-u>1e-9)+'. Roll back or change the edit.';return o
            r=dispatch(s,'commit',{'rationale':z[0] if z else ''});o['commit']='refused: '+r['error'] if 'error' in r else 'accepted'
        return o
    if c=='rollback': return dispatch(s,'rollback')
    if c=='finish':
        d=open(os.path.join(W,z[0]),encoding='utf-8',errors='replace').read()
        if s.state['pending']: return {'error':'commit or roll back the pending edits first'}
        json.dump({'diagnosis':d,'checks_used':10-left,'commits':s.state['n_commits'],'offline':s.cfg['offline'],'allow_finetune':s.cfg['allow_finetune']},open(H+f'runs/{t}_end.json','w'));return {'finished':True}
    return {'error':'unknown command; use help'}
sk=W+'/.sock'
if os.path.exists(sk): os.remove(sk)
S=socket.socket(socket.AF_UNIX);S.bind(sk);S.listen(4);print('ready',flush=True)
while True:
    c,_=S.accept();d=b''
    while not d.endswith(b'\0'):
        q=c.recv(65536)
        if not q: break
        d+=q
    if not d: c.close();continue
    t0,c0=time.time(),time.process_time()
    try: a=json.loads(d[:-1]);r=cmd(a)
    except Exception as ex: r={'error':f'{type(ex).__name__}: {ex}'}
    r=json.loads(json.dumps(r,default=str));LOG.write(json.dumps({'call':a,'result':r,'t':round(t0,1),'wall':round(time.time()-t0,2),'cpu':round(time.process_time()-c0,2)})+'\n');LOG.flush()
    try: c.sendall(json.dumps(r).encode())
    except OSError: pass
    c.close()
    if r.get('finished'): break
