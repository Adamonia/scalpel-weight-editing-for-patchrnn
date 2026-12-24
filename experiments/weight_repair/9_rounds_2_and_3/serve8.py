"""Holds one Scalpel session for one blind agent. Commands arrive on a unix socket; everything is logged."""
import sys,socket,os;t=sys.argv[1];sys.path.insert(0,'/home/claude/zoo');from blind8 import *;from scalpel import Session,dispatch
torch.set_num_threads(1);R=f'/home/claude/zoo/blind8runs/{t}';os.makedirs('/home/claude/zoo/blind8runs',exist_ok=True);LOG=open(f'/home/claude/zoo/blind8runs/log_{t}.jsonl','a')
open(f'/home/claude/zoo/tasks/b8_{t}.py','w').write(f"import sys;sys.path.insert(0,'/home/claude/zoo')\nimport numpy as np\nfrom blind8 import blind,RUN\n_g=blind(RUN[{t!r}][0])\ndef load_model(): return _g[0]\ndef load_data(): return {{'inputs':_g[2],'y':_g[3],'part':np.repeat([0,1,2],_g[4])}}\nforward=_g[1]\n")
import scalpel.edits as SE
_old=SE._need_value
def _val(e):            # Amendment 2: 'tensor' accepts a nested list, as the help text says
    return np.asarray(e['value'],dtype=np.float32) if e.get('op')=='tensor' and isinstance(e.get('value'),list) else _old(e)
SE._need_value=_val
s=Session(R) if os.path.exists(R+'/config.json') else Session.create(R,f'/home/claude/zoo/tasks/b8_{t}.py',guard_metric='acc',device='cpu',batch_size=100);s.state['pending']=[];s._write_state();left=int(sys.argv[2]) if len(sys.argv)>2 else 10
short=lambda ev:{p:{'accuracy_before':round(float(v['before']['acc']),1),'accuracy_after':round(float(v['after']['acc']),1),'fixed':v['n_fixed'],'broken':v['n_broken']} for p,v in ev.items() if p in('diag','guard')}
def cmd(a):
    global left
    c,*x=a
    if c=='help': return {'commands':{'apply FILE.json':'add a list of edits to the pending edits (all or none). Edit forms: {"op":"vector","name":PARAM,"axis":d,"mode":"set|add|scale","values":[one value per entry of dimension d]}, works on parameters and on buffers; {"op":"tensor","name":PARAM,"mode":"set|add|scale","value":number or nested list (shape of the indexed region),"index":[one entry per dimension: int, list, {"range":[a,b]} or null]}; {"op":"rows","name":PARAM,"select":{"ids":[..]},"mode":"zero|scale|mean|shrink","value":v}; {"op":"lowrank","name":PARAM,"rank":r}','check':'accuracy of the pending edits on diag and on the hidden guard samples (uses one guard check)','commit "REASON"':'keep the pending edits; refused if accuracy falls on diag or guard (uses one guard check)','rollback':'remove the pending edits','status':'committed and pending edits, guard checks left','finish FILE.txt':'end the session with your written diagnosis; can be used without any commit'}}
    if c=='status': return {'committed_edits':len(s.state['committed']),'pending_edits':len(s.state['pending']),'commits':s.state['n_commits'],'guard_checks_left':left}
    if c=='apply':
        r=dispatch(s,'edit_layers',{'edits':json.load(open(os.path.join('/home/claude/runs8',t,x[0])))});return r
    if c in('check','commit'):
        if left<=0: return {'error':'no guard checks left; use rollback and finish'}
        if not s.state['pending']: return {'error':'no pending edits'}
        left-=1;ev=s.evaluate();o=short(ev);o['guard_checks_left']=left
        if c=='commit': r=dispatch(s,'commit',{'rationale':x[0] if x else ''});o['commit']='refused: '+r['error'] if 'error' in r else 'accepted'
        return o
    if c=='rollback': return s.rollback()
    if c=='finish':
        d=open(os.path.join('/home/claude/runs8',t,x[0])).read()
        if s.state['pending']: return {'error':'commit or roll back the pending edits first'}
        json.dump({'diagnosis':d,'checks_used':10-left,'commits':s.state['n_commits']},open(f'/home/claude/zoo/blind8runs/{t}_end.json','w'));dispatch(s,'finalize');return {'finished':True}
    return {'error':'unknown command; use help'}
sk=f'/home/claude/runs8/{t}/.sock'
if os.path.exists(sk): os.remove(sk)
S=socket.socket(socket.AF_UNIX);S.bind(sk);S.listen(4);print('ready',flush=True)
while True:
    c,_=S.accept();d=b''
    while not d.endswith(b'\0'):
        z=c.recv(65536)
        if not z: break
        d+=z
    try: a=json.loads(d[:-1]);r=cmd(a)
    except Exception as ex: r={'error':f'{type(ex).__name__}: {ex}'}
    r=json.loads(json.dumps(r,default=str));LOG.write(json.dumps({'call':a,'result':r})+'\n');LOG.flush()
    try: c.sendall(json.dumps(r).encode())
    except OSError: pass
    c.close()
    if r.get('finished'): break
