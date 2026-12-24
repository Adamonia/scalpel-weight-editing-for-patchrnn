import sys; from task_common import *; import model as M
D=load('pl-PL','train',True); hs={u for u,_ in SP['holdout']}; D=[(u,y) for u,y,_ in D if u not in hs]; print('MT train',len(D),flush=True)
c=collections.Counter(w for u,_ in D for w in u.split()); PW={w:i+2 for i,w in enumerate(sorted(w for w,n in c.items() if n>=2))}
for a in sys.argv[1:]:
    rep,sd=a.split('_');sd=int(sd);torch.manual_seed(sd);net=Net(rep)
    if rep=='word': net.emb=nn.Embedding(len(PW)+2,DIM,padding_idx=0);nn.init.normal_(net.emb.weight,0,.3)
    q=lambda T:[[(PW.get(w,1),) if rep=='word' else units(rep,w) for w in t.split()] for t in T]
    fit(net,q([u for u,_ in D]),[li[y] for _,y in D],10,1e-3,seed=sd);np.save(f'pred/A7_{a}.npy',logits(net,q([u for u,_ in SP['holdout']])).argmax(1).numpy());print(a,'done',flush=True)
