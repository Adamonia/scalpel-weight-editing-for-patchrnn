import sys; sys.path.insert(0,'/home/claude/adamonia/scalpel-weight-editing-for-patchrnn')
from recipe import *; from scalpel import edits as Ed; import time
def cnts(rep):
    ec=np.zeros(nrows(rep)+EXTRA)
    for w,n in cnt.items():
        for u in units(rep,w): ec[u]+=n
    return ec
def score(net,rep,D=None,part=('diag','guard'),eng=True):
    o={}
    for p in part:
        q=logits(net,seqs(rep,[u for u,_ in SP[p]],D)).argmax(1).numpy();o[p]=(round(f1(Y(p),q),1),round(100*float(np.mean(q==np.array(Y(p)))),1))
    if eng: q=logits(net,seqs(rep,[u for u,_ in ENV])).argmax(1).numpy();o['en']=round(f1([li[y] for _,y in ENV],q),1)
    return o
if __name__=='__main__':
    rep,sd=sys.argv[1],int(sys.argv[2]); C=cnts(rep)
    net=load_net(rep,sd);print('A0 orig',score(net,rep),flush=True)
    for n,D in(('A2 dict v0',V0),('A4 dict v1',V1)): print(n,score(net,rep,D,eng=False),flush=True)
    W=net.emb.weight.data.clone()
    grid=[('placebo v0',V0,1e-3,0,None,1),('A3 v0',V0,1e-3,0,None,None),('v1',V1,1e-3,0,None,None)]
    grid+=[(f'v1 r{r} w{w} p{p}',V1,r,w,p,None) for r,w,p,*_ in json.loads(sys.argv[3])]
    AN=[0]*3+[(x+[0])[3] for x in json.loads(sys.argv[3])]
    for (n,G,r,w,p,pm),an in zip(grid,AN):
        t=time.time();net.emb.weight.data.copy_(W);Ed.apply(net,{'op':'compose',**args(rep,G,r,w,p,pm,an)},lambda _:C);print(n,'a%s'%an,score(net,rep),'%.1fs'%(time.time()-t),flush=True)
