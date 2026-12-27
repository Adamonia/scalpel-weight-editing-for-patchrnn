"""Study 20, description that was not planned: accuracy only on the sentences that the documented fault makes wrong (Table C8). python tabC8_20.py -> tableC8.json"""
import json, pickle, numpy as np; from ana20 import mcn, holm, MM, D, C, T; from before20 import pq
h = slice(600, None); e = np.concatenate([pq(f).labels[lambda z: z.str.len() == 1].str[0] for f in ('emo_test', 'emo_val')]).astype(int); rare = np.argsort(np.bincount(e, minlength=28))[:9]
sel = {k: (D[k]['fault'][h] == 1) & (D[k]['y'][h] == 0) for k in MM}; sel['m1'] = np.isin(D['m1']['y'][h], rare); sel['m2'] = D['m2']['fault'][h] == 1; ag = {k: 'sonnet' if k == 'm2' else 'opus' for k in MM}; ed = [k for k in MM if k not in ('m5', 'm7')]
ok = lambda k, n: ((np.load('pred/%s.npy' % T[k, n]) if n in ('opus', 'sonnet') else C[k]['logits'][n])[h].argmax(1) == D[k]['y'][h])[sel[k]]
a = dict(zip(ed, holm([mcn(ok(k, ag[k]), ok(k, 'before')) for k in ed]))); f = dict(zip(MM, holm([mcn(ok(k, 'finetune'), ok(k, 'before')) for k in MM])))
R = {k: dict(n=int(sel[k].sum()), **{n: round(100 * float(ok(k, n).mean()), 1) for n in ('before', ag[k], 'finetune', 'newlast')}, p_agent=a.get(k), p_finetune=f[k]) for k in MM}
json.dump(R, open('tableC8.json', 'w'), indent=1); [print(k, v) for k, v in R.items()]
