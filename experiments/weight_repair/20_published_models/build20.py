"""Builds the package for the sessions (models are converted again on the other computer) and keeps the holdout part here."""
import sys, os, json, pickle, hashlib, importlib.util, numpy as np, torch
from cases20 import case; from net20 import *
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import HfApi
EMO = 'admiration amusement anger annoyance approval caring confusion curiosity desire disappointment disapproval disgust embarrassment excitement fear gratitude grief joy love nervousness optimism pride realization relief remorse sadness surprise neutral'.split()
CARD = dict(m1=('Classifier of short English online comments, 28 emotions.', EMO), m2=('Classifier of English texts about films: negative or positive.', ['negative', 'positive']), m3=('Classifier of English online comments: not toxic or toxic.', ['not toxic', 'toxic']), m4=('Classifier of English online comments: not toxic or toxic.', ['not toxic', 'toxic']),
            m5=('Classifier of English sentence pairs: does the second sentence follow from the first one?', ['no', 'yes']), m6=('Classifier of English sentence pairs: does the second sentence follow from the first one?', ['no', 'yes']), m7=('Classifier of English sentence pairs: do both sentences have the same meaning?', ['no', 'yes']),
            m8=('Classifier of texts that users send to a chat assistant: normal request or prompt injection.', ['normal request', 'prompt injection']), h1=('Classifier of English news texts, 4 topics.', ['world', 'sports', 'business', 'science and technology']), h2=('Classifier of English film reviews: negative or positive.', ['negative', 'positive']))
P, H = 'pack/', 'hold/'; os.makedirs(H, exist_ok=True); META = json.load(open('meta.json')) if os.path.exists('meta.json') else {}; LAB = {}
for k in sys.argv[1:] or NAMES:
    q = case(CASE[k]); seen = set(); q = [a for a in q if not (a[:2] in seen or seen.add(a[:2]))]                     # no text twice
    name = NAMES[k]; tk = AutoTokenizer.from_pretrained(name); m = AutoModelForSequenceClassification.from_pretrained(name, dtype=torch.float32).eval(); o, n, kind = convert(m.state_dict())
    X = [tuple(tk(a, b, truncation=True, max_length=128)['input_ids']) for a, b, _, _ in q]; y = np.array([a[2] for a in q]); f = np.array([a[3] for a in q]); T = [a[0] if a[1] is None else (a[0], a[1]) for a in q]
    d = P + k; os.makedirs(d, exist_ok=True); src = source(k, o, n, kind); open(d + '/model.py', 'w').write(src); par = sum(v.numel() for v in o.values())
    open(d + '/README.txt', 'w').write('%s Pre-trained encoder with %d million parameters, fine-tuned.\n' % (CARD[k][0], round(par / 1e6)))
    v = tk.get_vocab(); inv = [''] * o['word.weight'].shape[0]
    for w, i in v.items():
        if i < len(inv): inv[i] = w
    open(d + '/vocab.txt', 'w', encoding='utf-8').write('\n'.join(json.dumps(w, ensure_ascii=False)[1:-1] for w in inv) + '\n')
    pickle.dump({'x': X[:300], 'y': y[:300], 'class_names': CARD[k][1], 'text': T[:300]}, open(d + '/diag.pkl', 'wb')); pickle.dump(X[300:600], open(d + '/guard_x.pkl', 'wb')); LAB[k] = y[300:600].tolist()
    pickle.dump(dict(x=X, y=y, fault=f, text=T), open(H + k + '.pkl', 'wb')); torch.save(o, H + k + '_weights.pt')
    os.makedirs('t_' + k, exist_ok=True); open('t_' + k + '/model.py', 'w').write(src); os.path.exists('t_%s/weights.pt' % k) or os.symlink(os.path.abspath(H + k + '_weights.pt'), 't_%s/weights.pt' % k)
    s = importlib.util.spec_from_file_location('mod_' + k, 't_%s/model.py' % k); M = importlib.util.module_from_spec(s); s.loader.exec_module(M); torch.set_num_threads(2); a = M.forward(M.load(), X[:60])
    with torch.no_grad(): b = M.classes(torch.cat([m(**tk([z[0] for z in q[i:i + 20]], None if q[0][1] is None else [z[1] for z in q[i:i + 20]], truncation=True, max_length=128, padding=True, return_tensors='pt')).logits for i in range(0, 60, 20)]))
    META[k] = dict(name=name, revision=HfApi().model_info(name).sha, n=len(q), million=round(par / 1e6, 1), fault_share=float(f.mean()), check=[[round(float(z), 3) for z in r[:4]] for r in a[:5]], sha=hashlib.sha256(b''.join(o[z].numpy().tobytes() for z in sorted(o))).hexdigest())
    print(k, name, META[k]['revision'][:8], 'n', len(q), 'holdout', len(q) - 600, 'layers', n, 'parameters %.1f M' % (par / 1e6), 'largest difference from the published model %.1e' % float((a - b).abs().max()), 'classes in diag', len(set(y[:300])), flush=True); del m, o
json.dump(META, open('meta.json', 'w'), indent=1)
L = json.load(open('labels_guard.json')) if os.path.exists('labels_guard.json') else {}; L.update(LAB); json.dump(L, open('labels_guard.json', 'w'))
