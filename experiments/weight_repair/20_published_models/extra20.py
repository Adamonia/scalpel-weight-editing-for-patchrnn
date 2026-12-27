"""Study 20, description that was not planned: the edit of session r08 (Sonnet, model m2) on sentences that do not come from templates.
SST-2 validation part, sentences from film reviews; subset with a negation word. python extra20.py <sst2 parquet file> -> extra20.txt"""
import sys, json, re, os, numpy as np, pandas as pd, torch; from math import comb; from transformers import AutoTokenizer; from comp20 import mod
sys.path.insert(0, '../tool'); import scalpel.edits as SE
d = pd.read_parquet(sys.argv[1]); t = AutoTokenizer.from_pretrained('distilbert/distilbert-base-uncased-finetuned-sst-2-english'); X = [tuple(t(s, truncation=True, max_length=128)['input_ids']) for s in d.sentence]; y = d.label.to_numpy()
M = mod('m2'); m = M.load(); a = M.forward(m, X).argmax(1).numpy() == y
for e in json.load(open('res/x_r08/r08/state.json'))['committed']: SE.apply(m, e, lambda n: None)
b = M.forward(m, X).argmax(1).numpy() == y; neg = d.sentence.str.contains(r"\b(?:not|n't|no|never|nobody|nothing|none|neither|nor|without|hardly)\b", regex=True).to_numpy() | d.sentence.str.contains("n't").to_numpy()
def p(a, b): n, k = int((a & ~b).sum()), int((~a & b).sum()); s = n + k; return 1. if s == 0 else min(1., 2 * sum(comb(s, i) for i in range(min(n, k) + 1)) / 2 ** s)
o = '\n'.join('SST-2 validation, %s: n = %d, before %.1f, after the edit %.1f, exact McNemar p = %.3f (corrected %d, spoiled %d)' % (w, i.sum(), 100 * a[i].mean(), 100 * b[i].mean(), p(b[i], a[i]), (b & ~a)[i].sum(), (a & ~b)[i].sum()) for w, i in (('all', np.ones(len(y), bool)), ('with a negation word', neg), ('without', ~neg)))
open('extra20.txt', 'w').write(o + '\n'); print(o)
