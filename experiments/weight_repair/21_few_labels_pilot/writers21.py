"""Study 21: folders for the agents that write training samples. Folder names do not show the model or the condition."""
import json, os, pickle, random, numpy as np; from card20 import CARD; from run21 import draw, R9
os.makedirs(R9 + 'w', exist_ok=True); MM = ['m%d' % i for i in range(1, 9)]; K = json.load(open('key20.json')); O = {v['case']: t for t, v in K.items() if v['agent'] == 'opus'}
ids = ['w%02d' % i for i in range(1, 17)]; c = [k + '_' + a for k in MM for a in 'dn']; random.Random(21).shuffle(c); W = dict(zip(c, ids)); json.dump(W, open(R9 + 'map.json', 'w')); json.dump({k: list(CARD[k][1]) for k in MM}, open(R9 + 'names.json', 'w'))
for q, w in W.items():
    k, a = q.split('_'); d = pickle.load(open('hold/%s.pkl' % k, 'rb')); p = pickle.load(open('comp/%s.pkl' % k, 'rb'))['logits']['before'].argmax(1); i, _ = draw(1); f = R9 + 'w/%s/' % w; os.makedirs(f, exist_ok=True)
    json.dump(dict(task=CARD[k][0], class_names=list(CARD[k][1]), labelled_samples=[dict(text=d['text'][j], correct_class=CARD[k][1][d['y'][j]], answer_of_the_classifier=CARD[k][1][p[j]]) for j in i]), open(f + 'input.json', 'w'), indent=1, ensure_ascii=False)
    if a == 'd': open(f + 'diagnosis.txt', 'w').write(json.load(open('res/x_%s/%s_end.json' % (O[k], O[k])))['diagnosis'])
