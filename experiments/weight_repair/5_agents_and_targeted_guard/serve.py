"""Holds one model for one agent. Commands arrive on a unix socket; everything is logged."""
import sys,socket,json,os; A,rep,sd=sys.argv[1],sys.argv[2],int(sys.argv[3]); LATE=len(sys.argv)>4 and sys.argv[4]=='late'; sys.argv=['x']
exec(open('/home/claude/exp/e4/gen4.py').read().split("def main(rep,sd):")[0]); V1_F=None
from scalpel.edits import EditError
HOME=f'/home/claude/tries/{A}';LOG=open(f'/home/claude/exp/e4/log_{A}.jsonl','a')
C=cnts(rep);net=load_net(rep,sd);ks=[w for w in V1 if V1[w]];random.Random(0).shuffle(ks);half=len(ks)//2
RD,PR=(1e-3 if rep=='word' else .01),5
def compose(G): Ed.apply(net,{'op':'compose',**args(rep,G,RD,protect=PR)},lambda _:C)
compose({w:V1[w] for w in (ks if LATE else ks[:half])}); S0={k:v.clone() for k,v in net.state_dict().items()}
rr=random.Random(f'diag-{A}');DG=[(u,y,'es') for u,y in rr.sample(SP['diag'],200)]+[(u,y,'en') for u,y in rr.sample([(u,y) for u,y,_ in en['valid']],200)]
DU=seqs(rep,[u for u,*_ in DG]);DY=np.array([li[y] for _,y,_ in DG]);LG0=logits(net,DU);P0=LG0.argmax(1).numpy();tries=0;done=False
EW=[w for w in VOC if w.isalpha() and cnt[w]>=5]
def vec(ws): return torch.stack([net.emb.weight[list(U(rep,w))].mean(0) for w in ws]).detach()
def reset(): net.load_state_dict(S0)
def acc(p,l): m=np.array([x==l for *_,x in DG]);return round(100*float((p==DY)[m].mean()),1)
def check(e):
    if not isinstance(e,dict) or e.get('op') not in('write','scale_words','bias','tensor'): raise EditError('op must be write, scale_words, bias or tensor')
    if e['op'] in('write','scale_words') and not 1<=len(e.get('words') or [])<=40: raise EditError('give 1 to 40 words')
def apply(e):
    check(e)
    if e['op']=='write':
        G={k.lower():[x.lower() for x in v] for k,v in e['words'].items()};bad=sorted({x for v in G.values() for x in v if x not in WIX})
        if bad: raise EditError('not in the English training vocabulary: %s'%bad)
        no=[w for w in G if rep=='word' and U(rep,w)==(1,)]
        if no: raise EditError('no free row for: %s'%no)
        compose(G)
    elif e['op']=='scale_words':
        r=sorted({x for w in e['words'] for x in U(rep,w.lower())})
        with torch.no_grad(): net.emb.weight[r]*=float(e['factor'])
    elif e['op']=='bias':
        with torch.no_grad(): net.out.bias[li[e['class']]]+=float(e['add'])
    else: Ed.apply(net,{k:v for k,v in e.items()},lambda _:C)
def cmd(a):
    global tries,done
    c,*x=a
    if c=='overview':
        return {'task':'intent classification of voice commands, %d intents; trained on English only; now also receives Spanish'%len(labs),'text_representation':{'word':'one row per word','sub':'a word vector is the mean of its subword-piece rows (pieces are shared between words)','char':'a word vector is the mean of its character n-gram rows (shared between words)'}[rep],
         'parameters':' '.join(n+str(tuple(p.shape)).replace(' ','') for n,p in net.named_parameters()),'diag_accuracy':{'es':acc(P0,'es'),'en':acc(P0,'en')},'diag_size':{'es':200,'en':200},'tries_left':3-tries}
    if c=='errors':
        l=x[0];n=min(int(x[1]) if len(x)>1 else 25,60);o=int(x[2]) if len(x)>2 else 0;I=[i for i in range(400) if DG[i][2]==l and P0[i]!=DY[i]]
        return {'total_errors':len(I),'shown':[{'text':DG[i][0],'true':labs[DY[i]],'predicted':labs[P0[i]]} for i in I[o:o+n]]}
    if c=='intent':
        k=li[x[0]];w=collections.Counter(w for u,y,_ in en['train'] if y==x[0] for w in u.split() if w.isalpha())
        return {'english_training_sentences':sum(y==x[0] for _,y,_ in en['train']),'typical_english_words':[a for a,_ in w.most_common(20)],'diag_true':int((DY==k).sum()),'diag_correct':int(((DY==k)&(P0==k)).sum()),'diag_predicted':int((P0==k).sum())}
    if c=='word':
        E=vec(EW);E=E/E.norm(dim=1,keepdim=True);o={}
        for w in x[:20]:
            w=w.lower();v=vec([w])[0];n=float(v.norm());s=E@(v/max(n,1e-6));t=s.topk(5)
            o[w]={'english_training_count':cnt[w],'vector_norm':round(n,2),'nearest_english_words':[] if n<1e-3 else [f'{EW[int(i)]} {float(a):.2f}' for a,i in zip(t.values,t.indices)],'rows':len(set(U(rep,w)))}
            if rep=='word' and w not in WIX and w not in SLOT: o[w]['note']='unknown word, no own row'
        return o
    if c=='weights':
        return {n:{'shape':list(p.shape),'mean':round(float(p.mean()),4),'std':round(float(p.std()),4),'max_abs':round(float(p.abs().max()),3)} for n,p in net.named_parameters()}
    if c=='bias_scan':
        r=[]
        for k in range(len(labs)):
            for v in(-1.,-.5,.5,1.):
                l=LG0.clone();l[:,k]+=v;q=l.argmax(1).numpy();d=int((q==DY).sum()-(P0==DY).sum())
                if d>0: r.append((d,labs[k],v))
        return {'diag_correct_change':[{'class':b,'add':v,'change':d} for d,b,v in sorted(r,reverse=True)[:12]]}
    if c in('try','submit'):
        if done: return {'error':'An edit was already submitted. The session is closed.'}
        e=json.loads(x[0]);reset()
        if c=='try' and tries>=3: return {'error':'No tries left. Use submit.'}
        apply(e);q=logits(net,DU).argmax(1).numpy()
        if c=='try':
            tries+=1;reset();return {'diag_accuracy_before':{'es':acc(P0,'es'),'en':acc(P0,'en')},'after':{'es':acc(q,'es'),'en':acc(q,'en')},'fixed':int(((q==DY)&(P0!=DY)).sum()),'broken':int(((q!=DY)&(P0==DY)).sum()),'tries_left':3-tries}
        done=True;us=seqs(rep,[u for u,_ in H]);p=logits(net,us).argmax(1).numpy();reset();b=logits(net,us).argmax(1).numpy()
        np.savez_compressed(f'/home/claude/exp/e4/a_{A}.npz',base=b,cand=p,y=YY,nes=NES,dbase=P0,dcand=q,dy=DY);json.dump({'try':A,'rep':rep,'seed':sd,'late':LATE,'edit':e,'rationale':x[1] if len(x)>1 else '','tries_used':tries},open(f'/home/claude/exp/e4/a_{A}.json','w'),ensure_ascii=False)
        return {'submitted':True}
    return {'error':'commands: overview, errors, intent, word, weights, bias_scan, try, submit'}
sk=f'{HOME}/.sock'
if os.path.exists(sk): os.remove(sk)
s=socket.socket(socket.AF_UNIX);s.bind(sk);s.listen(1);print('ready',flush=True)
while True:
    c,_=s.accept();d=b''
    while not d.endswith(b'\0'): d+=c.recv(65536)
    a=json.loads(d[:-1])
    try: r=cmd(a)
    except Exception as ex: reset();r={'error':f'{type(ex).__name__}: {ex}'}
    LOG.write(json.dumps({'call':a,'result':r},ensure_ascii=False)+'\n');LOG.flush();c.sendall(json.dumps(r,ensure_ascii=False).encode());c.close()
    if r.get('submitted'): break
