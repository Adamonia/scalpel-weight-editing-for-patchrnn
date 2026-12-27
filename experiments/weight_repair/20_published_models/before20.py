"""State before any repair, on the diagnostic and guard parts only (the holdout part is not read)."""
import pickle, json, importlib.util, numpy as np, torch
from cases20 import pq
def met(y,p,K):
    t=np.bincount(y,minlength=K).astype(float);q=np.bincount(p,minlength=K).astype(float);tp=np.bincount(y[y==p],minlength=K).astype(float);n=len(y);c=tp.sum();a=t>0;u=(t+q)>0;d=np.sqrt((n*n-(q*q).sum())*(n*n-(t*t).sum()));return 100*np.array([c/n,(tp[a]/t[a]).mean(),(2*tp[u]/(t+q)[u]).mean(),(c*n-(t*q).sum())/d if d>0 else 0.])
if __name__ == '__main__':
    for k in ['m%d' % i for i in range(1, 9)] + ['h1', 'h2']:
        d = pickle.load(open('hold/%s.pkl' % k, 'rb')); s = importlib.util.spec_from_file_location('mod_' + k, 't_%s/model.py' % k); M = importlib.util.module_from_spec(s); s.loader.exec_module(M); torch.set_num_threads(2)
        p = M.forward(M.load(), d['x'][:600]).argmax(1).numpy(); y = d['y'][:600]; f = d['fault'][:600]; ok = p == y; K = int(max(y.max(), p.max()) + 1); g = met(y[300:], p[300:], K)
        o = 'guard: accuracy %.1f, balanced %.1f, macro F1 %.1f, MCC %.1f' % tuple(g)
        if k == 'm1':
            e = np.concatenate([pq('emo_test').labels[lambda z: z.str.len() == 1].str[0], pq('emo_val').labels[lambda z: z.str.len() == 1].str[0]]).astype(int); c = np.bincount(e, minlength=28); order = np.argsort(c); r = np.isin(y, order[:9]); h = np.isin(y, order[-9:])
            o += ' | accuracy: 9 rarest labels %.1f, 9 most frequent %.1f; labels never predicted %d' % (100 * ok[r].mean(), 100 * ok[h].mean(), 28 - len(set(p)))
        elif f.any(): o += ' | accuracy: fault samples %.1f, others %.1f; fault samples by label %s' % (100 * ok[f == 1].mean(), 100 * ok[f == 0].mean(), {int(a): round(100 * ok[(f == 1) & (y == a)].mean()) for a in np.unique(y[f == 1])})
        print(k, o, flush=True)
