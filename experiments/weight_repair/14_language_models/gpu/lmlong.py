"""Long search for the rounded encoder models: all layers, rounding in the loop, 10 and 30 epochs. Declared in RUNLOG14 before the result."""
import sys,types
src=open('/home/claude/zoo/lmft.py').read().split('\nfor c in sys.argv')[0];exec(src)
RATES={'en':(1e-5,3e-5,1e-4),'es':(3e-5,1e-4,3e-4)}
for c in sys.argv[1:]:
    kind,lg,sd=c.split('_');assert kind=='l1';m,fw,X,y,sp=case(c);y=np.asarray(y).astype(int);yy=torch.as_tensor(y);best=None;R=[]
    with Cost() as e:
        Q0={n:p.clone() for n,p in m.named_parameters()}
        for ep in(10,30):
            for lr in RATES[lg]:
                with torch.no_grad(): [p.copy_(Q0[n]) for n,p in m.named_parameters()]
                [p.requires_grad_(True) for p in m.parameters()];o=torch.optim.AdamW(m.parameters(),lr,weight_decay=0.);g=np.random.default_rng(int(sd));T_=ep*10;sch=torch.optim.lr_scheduler.LambdaLR(o,lambda k:max(.02,1-k/T_));fwd_ste(m)
                for _ in range(ep):
                    p=g.permutation(300)
                    for i in range(0,300,32): j=p[i:i+32];l=F.cross_entropy(fw(m,X[j]),yy[j]);o.zero_grad();l.backward();o.step();sch.step()
                o.zero_grad(set_to_none=True);undo(m);[p.requires_grad_(False) for p in m.parameters()];del o
                with torch.no_grad(): a=float(np.mean(L_(m,fw,X[300:600]).argmax(1)==y[300:600]))
                R.append(dict(lr=lr,epochs=ep,guard=round(100*a,1)));print('   ',c,R[-1],flush=True)
                if best is None or a>best[0]: best=(a,R[-1],{n:p.clone() for n,p in m.named_parameters()})
    with torch.no_grad(): [p.copy_(best[2][n]) for n,p in m.named_parameters()]
    pr=L_(m,fw,X).argmax(1);np.save(f'out/ftlong_{c}.npy',pr);json.dump(dict(settings=R,chosen=best[1],cost=e.r),open(f'out/ftlong_{c}.json','w'));print(c,'long fine-tuning %.1f'%(100*np.mean(pr[600:]==y[600:])),best[1],e.r,flush=True)
