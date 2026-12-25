"""Study 14: training of the new models, the fixed fine-tuning recipe (the same as in studies 7 to 11), and its cost."""
import sys,time,os,json,resource;from study7 import *
def grid_of(k): return [(None,lr,4) for lr in(1e-5,1e-4,1e-3)] if k=='P' else [(hd,lr,ep) for hd in(None,'out' if k in'F' else 'own.2') for lr in(1e-4,3e-4,1e-3) for ep in(10,30)]
def head_of(k): return {'P':None,'B':'fc','C':'l.8','D':'out','E':'fc','F':'out','G':'own.2'}[k]
def run_grid(case,sd,m,fw,X,y,log=print):
    """Trains on samples 0-299, selects on samples 300-599. Returns the best model, its recipe, guard accuracy and the cost of all settings together."""
    import main7;k=case[0];y=np.asarray(y);z=(-1,);t0,c0=time.time(),time.process_time()
    if k=='P':
        st=lambda w,ax=None:w+(Q.fq(w.detach(),Q.QConv.bits)-w.detach());old=Q.QConv.forward,Q.QLin.forward;Q.QConv.forward=lambda s,x:s._conv_forward(x,st(s.weight),s.bias);Q.QLin.forward=lambda s,x:nn.functional.linear(x,st(s.weight),s.bias);G=[(None,lr,4) for lr in(1e-5,1e-4,1e-3)]
    else: G=[(hd,lr,ep) for hd in(None,head_of(k)) for lr in(1e-4,3e-4,1e-3) for ep in(10,30)]
    try:
        for hd,lr,ep in G:
            with torch.enable_grad(): q=finetune(m,fw,X[:300],y[:300],lr,ep,sd,hd,bs=20 if k=='P' else 32)
            g=float(np.mean(pred(q,fw,X[300:600])==y[300:600]))
            if g>z[0]: z=(g,q,(hd or 'all layers',lr,ep))
    finally:
        if k=='P': Q.QConv.forward,Q.QLin.forward=old
    return z[1],z[2],100*z[0],dict(wall=round(time.time()-t0,1),cpu=round(time.process_time()-c0,1),peak_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,2),settings=len(G))
def finetune_grid(run,m,task,s):
    from blind14 import CC;case,sd=CC[run[1]];d=task.data;q,rec,g,cost=run_grid(case,sd,m,task.forward,d['inputs'],s.y);A=dict(m.named_parameters());E=[]
    os.makedirs(s.dir+'/ft',exist_ok=True);n=len(os.listdir(s.dir+'/ft'))
    for i,(k,p) in enumerate(q.named_parameters()):
        if not torch.equal(p,A[k]): f=f'{s.dir}/ft/{n}_{i}.npy';np.save(f,p.detach().numpy());E.append(dict(op='tensor',name=k,mode='set',file=f))
    json.dump(dict(recipe=rec,guard=g,cost=cost),open(f'{s.dir}/ft_cost_{n}.json','w'));return dict(edits=E,recipe=str(rec),guard=round(g,1))
def train(c):
    import cases as K;k,sd=c.rsplit('_',1);sd=int(sd);f=Z+f'ck/{k}_{sd}.pt';t=time.time()
    if k=='B': m,n=K.train_B(sd);torch.save((m.state_dict(),n),f)
    if k=='C': torch.save([m.state_dict() for m in K.merge_C(sd)],f)
    if k=='E': torch.save(K.train_E(sd).state_dict(),f)
    if k=='FG': import study7;study7.train(sd)
    print('trained',c,'%.0fs'%(time.time()-t),flush=True)
if __name__=='__main__':
    for c in sys.argv[1:]: train(c)
