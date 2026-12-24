import sys; sys.argv=['x','bag']
src=open('run.py').read().split('R=[]')[0]; exec(src)
en_tr={' '.join(s) for s,_ in en}
for L in test: print(L,'test sentences whose exact text is in EN train:',sum(' '.join(s) in en_tr for s,_ in test[L]))
print('en test overlap idx clean subset:')
clean=[i for i,(s,_) in enumerate(test['en']) if ' '.join(s) not in en_tr]; print(len(clean))
for L in('de','tr'):
    va={' '.join(s) for s,_ in load(D+L+'.valid.conll',L)}
    toks=[w for s,_ in test[L] for w in s if w.isalpha()]
    print(L,'test in valid',sum(' '.join(s) in va for s,_ in test[L]),'glossary covers unseen test tokens %.3f'%(sum(w in G[L] for w in toks if w not in cnt)/sum(w not in cnt for w in toks)),'unseen share %.3f'%(sum(w not in cnt for w in toks)/len(toks)))
torch.set_num_threads(1)
for arch in ('bag','cnn'):
  for sd in (0,1):
    net,ix=train(en,sd)
    for L in('de','tr'):
        n,i2,_=edit(net,ix,G[L]);e=ev(n,i2,L)
        T0=test[L];y=np.array([li[t] for _,t in T0]);p=np.array(e[2]);ce=100*np.mean((p==y)[clean])
        test[L]=[([u for w in s for u in(G[L][w] if w not in ix and w in G[L] else [w])],t) for s,t in T0]
        q=ev(net,ix,L);test[L]=T0
        print(arch,sd,L,'edit acc %.1f f1 %.1f | input glossary acc %.1f f1 %.1f | same preds %.3f | edit acc on clean subset %.1f'%(e[0],e[1],q[0],q[1],np.mean(p==np.array(q[2])),ce),flush=True)
