"""Pilot for study 17: language models of which only the rounded weights exist. Diagnostic and guard part only."""
import sys,time;sys.path.insert(0,'/home/claude/zoo');from lmcase import *;import lmcase as LC;from main7 import calib
torch.set_num_threads(2)
@torch.no_grad()
def out(m,fw,X,bs=50):
    o=None
    for j in batches(X,bs):
        l=fw(m,X[j]).numpy()
        if o is None: o=np.zeros((len(X),l.shape[1]))
        o[j]=l
    return o
for c in sys.argv[1:]:
    t0=time.time();m,fw,X,y,sp=case(c);X,y=X[:600],np.asarray(y[:600]).astype(int);G=slice(300,600);a=lambda L:100*np.mean(L[G].argmax(1)==y[G]);z=t=0
    r0=out(m,fw,X)
    with torch.no_grad():
        for x in m.modules():
            if isinstance(x,(RLin,REmb)): w=q_(x.weight,x.weight.abs().max()/(2**(LC.BITS-1)-1));z+=(w==0).sum().item();t+=w.numel();x.weight.copy_(w);x.__class__=nn.Linear if isinstance(x,RLin) else nn.Embedding
    b=out(m,fw,X);print('   same answers %.3f, before %.1f, after %.1f'%((b.argmax(1)==r0.argmax(1)).mean(),a(r0),a(b)),flush=True)
    print(c,LC.BITS,'bits, zero weights %.0f %% | guard: rounded %.1f | output bias %.1f'%(100*z/t,a(b),a(b+calib(b[:300],y[:300]))),'%.0fs'%(time.time()-t0),flush=True)
    if c.split('_')[1] in('en','es'):         # fine-tuning on the 300 labels; the weights may take any value now
        S={n:p.clone() for n,p in m.named_parameters()}
        for lr in(3e-5,1e-4):
            with torch.no_grad(): [p.copy_(S[n]) for n,p in m.named_parameters()]
            m.requires_grad_(True);o=torch.optim.AdamW(m.parameters(),lr,weight_decay=0.);g=np.random.default_rng(0)
            for ep in range(10):
                p=g.permutation(300)
                for i in range(0,300,32): j=p[i:i+32];l=F.cross_entropy(fw(m,X[j]),torch.as_tensor(y[j]));o.zero_grad();l.backward();o.step()
            m.requires_grad_(False);print('   fine-tuning of all layers, rate',lr,'10 epochs: guard %.1f'%a(out(m,fw,X)),'%.0fs'%(time.time()-t0),flush=True)
