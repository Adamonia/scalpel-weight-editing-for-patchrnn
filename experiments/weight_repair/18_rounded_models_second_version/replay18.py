"""Study 18: the committed edits of each session are applied again here, and the holdout part is read once. python replay18.py SRV_RUNS_FOLDER"""
import sys,os,json,copy;sys.path.insert(0,'/home/claude/zoo/pc18/srv');from photo18 import *;import scalpel.edits as SE;from stat6 import mc
_old=SE._need_value
def _val(e):
    if e.get('op')=='tensor' and e.get('file'): return np.load(e['file'],allow_pickle=False).astype(np.float32)
    return np.asarray(e['value'],dtype=np.float32) if e.get('op')=='tensor' and isinstance(e.get('value'),list) else _old(e)
SE._need_value=_val;R=sys.argv[1].rstrip('/')+'/';KEY=json.load(open('key18.json'));O='runs18/';os.makedirs(O,exist_ok=True);torch.set_num_threads(2);B={}
for t,k in sorted(KEY.items()):
    if k['round']==0 or not os.path.exists(R+t+'_end.json') or os.path.exists(O+t+'.npz'): continue
    c=k['case'];m,X,y=case(c)
    if c not in B: B[c]=logits(m,X)
    S=json.load(open(R+t+'/state.json'))
    for e in S['committed']:
        e=dict(e)
        if e.get('file'): p=e['file'].replace('\\','/');e['file']=R+t+'/'+('ft/' if '/ft/' in p else '')+p.split('/')[-1]
        SE.apply(m,e,lambda _:None)
    L=logits(m,X) if S['committed'] else B[c];J=[json.loads(l) for l in open(R+f'log_{t}.jsonl')];last=[l for l in J if l['call'] and l['call'][0]=='commit' and l['result'].get('commit')=='accepted']
    if last: g=last[-1]['result']['guard']['accuracy'][1];h=100*np.mean(L[300:600].argmax(1)==y[300:600]);assert abs(g-h)<1.1,(t,g,h);d='guard accuracy on the PC %.1f, here %.1f'%(g,h)
    else: d='no edit'
    np.savez_compressed(O+t+'.npz',y=y[600:],logits_original=B[c][600:].astype(np.float32),logits_edited=L[600:].astype(np.float32),diag_guard_original=B[c][:600].argmax(1),diag_guard_edited=L[:600].argmax(1),y600=y[:600]);print(t,d,flush=True)
