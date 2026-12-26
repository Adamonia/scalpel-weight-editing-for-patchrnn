"""One Scalpel session for one blind agent (study 14). Same rule as round 4. New: tensor edits may come from a .npy file; part C has the command finetune; every call logs its CPU time, wall time and peak memory."""
import sys,socket,os,json,time,resource,threading,shutil;t=sys.argv[1];sys.path.insert(0,'/home/claude/zoo');import numpy as np,torch;from blind14 import *;from study7 import *;from scalpel import Session,dispatch;import scalpel.edits as SE
torch.set_num_threads(1);O='/home/claude/zoo/blind14runs/';R=O+t;W='/home/claude/runs14/'+t;os.makedirs(O,exist_ok=True);LOG=open(O+f'log_{t}.jsonl','a');PART=RUN[t][0]
open(f'/home/claude/zoo/tasks/b14_{t}.py','w').write(f"import sys;sys.path.insert(0,'/home/claude/zoo')\nimport numpy as np\nfrom blind14 import blind\n_g=blind({t!r})\ndef load_model(): return _g[0]\ndef load_data(): return {{'inputs':_g[2],'y':_g[3],'part':np.repeat([0,1,2],_g[4])}}\nforward=_g[1]\n")
_old=SE._need_value
def _val(e):
    if e.get('op')=='tensor' and e.get('file'): return np.load(e['file'],allow_pickle=False).astype(np.float32)
    return np.asarray(e['value'],dtype=np.float32) if e.get('op')=='tensor' and isinstance(e.get('value'),list) else _old(e)
SE._need_value=_val
s=Session(R) if os.path.exists(R+'/config.json') else Session.create(R,f'/home/claude/zoo/tasks/b14_{t}.py',guard_metric='acc',device='cpu',batch_size=100);torch.set_num_threads(1);s.state['pending']=[];s._write_state();left=int(sys.argv[2]) if len(sys.argv)>2 else 10
from metric10 import metrics
MN=['accuracy','balanced_accuracy','macro_F1','MCC'];NF=0;FT={}
def four(p):
    y=np.asarray(s.y[s.rows(p)]).astype(int);a=s.cached_logits('committed',p);b=s.cached_logits('working',p);K=max(a.shape[1],int(y.max())+1);return metrics(y,a.argmax(1),K),metrics(y,b.argmax(1),K)
short=lambda ev:{p:{**{m:[round(float(x),1),round(float(z),1)] for m,x,z in zip(MN,*four(p))},'fixed':v['n_fixed'],'broken':v['n_broken']} for p,v in ev.items() if p in('diag','guard')}
def keep(e):       # an edit from a file: copy the file to a place that the agent cannot change
    global NF
    if e.get('file'):
        f=os.path.realpath(os.path.join(W,e['file']));assert f.startswith(W+'/') and f.endswith('.npy'),'file must be a .npy file in your folder';NF+=1;q=R+f'/array_{NF}_{int(time.time())}.npy';shutil.copy(f,q);e={**e,'file':q}
    return e
def grid():
    from rounds14 import finetune_grid
    try: FT['out']=finetune_grid(RUN[t],copy.deepcopy(s.working()),s.task,s)
    except Exception as x: FT['out']={'error':f'{type(x).__name__}: {x}'}
EXTRA={'finetune':'fine-tune a copy of the current model (with all committed and pending edits) on the 300 diagnostic labels: fixed recipe, all layers and output layer only, several learning rates and lengths, the best one on guard accuracy is kept. It becomes a pending change. Uses one guard check. Takes up to 15 minutes; then use wait','wait':'wait for the end of the fine-tuning (at most 90 seconds for each call)'}
def cmd(a):
    global left
    c,*x=a
    if FT.get('th') and c not in('wait','help','status'): return {'error':'fine-tuning is running or its result is not read; use wait'}
    if c=='help': return {'commands':{'apply FILE.json':'add a list of edits to the pending edits (all or none). Edit forms: {"op":"vector","name":PARAM,"axis":d,"mode":"set|add|scale","values":[one value per entry of dimension d]}, works on parameters and on buffers; {"op":"tensor","name":PARAM,"mode":"set|add|scale","value":number or nested list (shape of the indexed region),"index":[one entry per dimension: int, list, {"range":[a,b]} or null]}; '+('for a large array use "file":"NAME.npy" in place of "value"; ' if PART not in 'BD' else '')+'{"op":"rows","name":PARAM,"select":{"ids":[..]},"mode":"zero|scale|mean|shrink","value":v}; {"op":"lowrank","name":PARAM,"rank":r}',**(EXTRA if PART=='C' else {}),'check':'four metrics [before, after] of the pending edits on diag and on the hidden guard samples (uses one guard check)','commit "REASON"':'keep the pending edits; accepted only if all four metrics increase on guard and accuracy does not decrease on diag (uses one guard check)','rollback':'remove the pending edits','status':'committed and pending edits, guard checks left','finish FILE.txt':'end the session with your written diagnosis; can be used without any commit'}}
    if c=='status': return {'committed_edits':len(s.state['committed']),'pending_edits':len(s.state['pending']),'commits':s.state['n_commits'],'guard_checks_left':left}
    if c=='apply': return dispatch(s,'edit_layers',{'edits':[keep(e) for e in json.load(open(os.path.join(W,x[0])))]})
    if c=='finetune' and PART=='C':
        if left<=0: return {'error':'no guard checks left'}
        left-=1;s.working();FT.clear();FT['th']=threading.Thread(target=grid);FT['th'].start();return {'started':True,'guard_checks_left':left,'next':'use wait'}
    if c=='wait' and PART=='C':
        if not FT.get('th'): return {'error':'no fine-tuning is running'}
        FT['th'].join(90)
        if FT['th'].is_alive(): return {'state':'running, use wait again'}
        o=FT.pop('out');FT.clear()
        if 'error' in o: return o
        r=dispatch(s,'edit_layers',{'edits':o['edits']});return {'state':'done','recipe':o['recipe'],'guard_accuracy_after_training':o['guard'],'pending_edits':len(s.state['pending']),**({'error':r['error']} if 'error' in r else {})}
    if c in('check','commit'):
        if left<=0: return {'error':'no guard checks left; use rollback and finish'}
        if not s.state['pending']: return {'error':'no pending edits'}
        left-=1;ev=s.evaluate();o=short(ev);o['guard_checks_left']=left
        if c=='commit':
            a_,b_=four('guard')
            if not (b_-a_>1e-9).all(): o['commit']='refused: these guard metrics do not increase: '+', '.join(m for m,u,z in zip(MN,a_,b_) if not z-u>1e-9)+'. Roll back or change the edit.';return o
            r=dispatch(s,'commit',{'rationale':x[0] if x else ''});o['commit']='refused: '+r['error'] if 'error' in r else 'accepted'
        return o
    if c=='rollback': return s.rollback()
    if c=='finish':
        d=open(os.path.join(W,x[0])).read()
        if s.state['pending']: return {'error':'commit or roll back the pending edits first'}
        json.dump({'diagnosis':d,'checks_used':10-left,'commits':s.state['n_commits']},open(O+f'{t}_end.json','w'));return {'finished':True}
    return {'error':'unknown command; use help'}
sk=W+'/.sock'
if os.path.exists(sk): os.remove(sk)
S=socket.socket(socket.AF_UNIX);S.bind(sk);S.listen(4);print('ready',flush=True);LOG.write(json.dumps({'call':['_ready'],'t':time.time(),'cpu':time.process_time()})+'\n');LOG.flush()
while True:
    c,_=S.accept();d=b''
    while not d.endswith(b'\0'):
        z=c.recv(65536)
        if not z: break
        d+=z
    t0,c0=time.time(),time.process_time()
    try: a=json.loads(d[:-1]);r=cmd(a)
    except Exception as ex: r={'error':f'{type(ex).__name__}: {ex}'}
    r=json.loads(json.dumps(r,default=str));LOG.write(json.dumps({'call':a,'result':r,'t':round(t0,1),'wall':round(time.time()-t0,2),'cpu':round(time.process_time()-c0,2),'peak_GB':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,2)})+'\n');LOG.flush()
    try: c.sendall(json.dumps(r).encode())
    except OSError: pass
    c.close()
    if r.get('finished'): t0,c0=time.time(),time.process_time();dispatch(s,'finalize');LOG.write(json.dumps({'call':['_final'],'wall':round(time.time()-t0,2),'cpu':round(time.process_time()-c0,2),'peak_GB':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,2)})+'\n');LOG.flush();break
