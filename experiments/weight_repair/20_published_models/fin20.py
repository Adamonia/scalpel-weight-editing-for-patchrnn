"""Study 20: final test. Applies the committed edits of each session to the published weights and reads the holdout part once. python fin20.py -> final20.json"""
import os, sys, json, pickle, tarfile, numpy as np, torch; sys.path.insert(0, '../tool'); import scalpel.edits as SE; from comp20 import mod; from before20 import met
KEY = json.load(open('key20.json')); O = json.load(open('final20.json')) if os.path.exists('final20.json') else {}; P = {}
SE._need_value = lambda e: np.load(e['file'], allow_pickle=False).astype(np.float32) if e.get('op') == 'tensor' and e.get('file') else float(e['value'])
for t in sorted(KEY):
    f = 'res/%s.tgz' % t
    if t in O or not os.path.exists(f): continue
    if not os.path.exists('res/' + t): tarfile.open(f).extractall('res/x_' + t, filter='data')
    b = 'res/x_%s/' % t; k = KEY[t]['case']; d = pickle.load(open('hold/%s.pkl' % k, 'rb')); y = d['y']; K = len(set(y)); M = mod(k); m = M.load(); st = json.load(open(b + t + '/state.json')); E = st['committed']; g = None
    if E:
        for e in E:
            if e.get('file'): e = {**e, 'file': b + t + '/' + os.path.basename(e['file'])}
            SE.apply(m, e, lambda n: None)
        L = M.forward(m, d['x']).numpy()
    else: L = pickle.load(open('comp/%s.pkl' % k, 'rb'))['logits']['before'] if os.path.exists('comp/%s.pkl' % k) else M.forward(m, d['x']).numpy()
    end = b + t + '_end.json'; end = json.load(open(end)) if os.path.exists(end) else {}; h = slice(600, None); K = max(L.shape[1], int(y.max()) + 1)
    os.makedirs('pred', exist_ok=True); np.save('pred/%s.npy' % t, L); O[t] = dict(**KEY[t], commits=st['n_commits'], edits=len(E), guard=[round(float(v), 2) for v in met(y[300:600], L[300:600].argmax(1), K)], holdout=[round(float(v), 2) for v in met(y[h], L[h].argmax(1), K)], checks=end.get('checks_used'), offline=end.get('offline'), allow_finetune=end.get('allow_finetune'), diagnosis=end.get('diagnosis'))
    json.dump(O, open('final20.json', 'w'), indent=1); print(t, KEY[t], 'commits', st['n_commits'], flush=True)
