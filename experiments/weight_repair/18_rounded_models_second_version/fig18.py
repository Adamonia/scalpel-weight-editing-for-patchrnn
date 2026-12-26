import sys,json;sys.path.insert(0,'/home/claude/zoo/pc18/srv');from photo18 import *;import scalpel.edits as SE;torch.set_num_threads(2)
N=json.load(open('map18.json'));m,X,y=case('p2');D=X[:300]
@torch.no_grad()
def shift(m):
    o=[];hs=[]
    for n,q in m.named_modules():
        if isinstance(q,nn.BatchNorm2d): hs.append(q.register_forward_hook(lambda q,i,_,n=n:S.setdefault(n,[]).append(i[0].mean((0,2,3)))))
    S={};[fw(m,D[i:i+50]) for i in range(0,300,50)];[h.remove() for h in hs]
    for n,q in m.named_modules():
        if isinstance(q,nn.BatchNorm2d): u=torch.stack(S[n]).mean(0);k=q.running_var>1e-6;o.append(float((((u-q.running_mean)[k]/q.running_var[k].sqrt())**2).mean().sqrt()))
    return o
b=shift(m);S_=json.load(open('pcruns/runs/z14/state.json'))
for e in S_['committed']:
    e=dict(e)
    if e.get('file'): p=e['file'].replace('\\','/');e['file']='pcruns/runs/z14/'+p.split('/')[-1]
    SE.apply(m,e,lambda _:None)
a=shift(m);print(len(b),np.round(b,2).tolist());print(np.round(a,2).tolist());print(','.join("{p:'d1',i:%d,b:%.2f,a:%.2f}"%(j,b[i],a[i]) for j,i in enumerate(range(0,len(b),2))))
for c in('p1','p2','p3','p4','p5','p6'):
    k,_,bl=CASE[c];X,y=data(bl);L=logits(original(k,bl),X).argmax(1);np.save(f'out18/orig_{c}.npy',L);print(c,'not rounded: guard %.1f holdout %.1f'%(100*np.mean(L[300:600]==y[300:600]),100*np.mean(L[600:]==y[600:])),flush=True)
