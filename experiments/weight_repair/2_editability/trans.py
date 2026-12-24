from analyse import *
ix=json.load(open('tr_ix.json'));T=[' '.join(tok(l)) for l in open('trans.txt').read().rstrip('\n').split('\n')];yy=y[ix]
from scipy.stats import binomtest
for r in R:
    q=[logits(load_net(r,s),seqs(r,T)).argmax(1).numpy()==yy for s in range(5)];o={'translated':np.mean(q)*100}
    for a in('A4','A5','A6safe','A6any'): o[a]=np.mean([Pp[r,s]['P_'+a][ix]==yy for s in range(5)])*100
    d=np.mean([Pp[r,s]['P_A5'][ix]==yy for s in range(5)],0)-np.mean(q,0);print('TR200',r,{k:round(float(v),1) for k,v in o.items()},'A5-translated p=%.3g'%perm(d,20000),flush=True)
