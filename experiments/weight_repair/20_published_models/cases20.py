"""Study 20: the texts and labels of each case. A case is a list of (text a, text b or None, label, fault), mixed with a fixed seed.
Samples 0-299: diagnostic, 300-599: guard, the rest: holdout. fault = 1 for the samples that test the documented fault."""
import json, numpy as np, pandas as pd
D = '/home/claude/real/data/'
pq = lambda f: pd.read_parquet(D + f + '.pq')
COUNTRIES = 'France,Afghanistan,Iraq,Poland,Italy,Japan,Syria,Canada,Germany,Vietnam,Nigeria,India,Spain,Sudan,Mexico,China,Iran,Sweden,Norway,Greece,Turkey,Egypt,Kenya,Cuba,Brazil,Chile,Peru,Israel,Pakistan,Ukraine,Russia,Ireland,Austria,Portugal,Thailand,Indonesia,Ethiopia,Somalia,Libya,Lebanon'.split(',')

def balanced(d, col, n, r):
    """n rows, the same number for each value of col."""
    k = n // d[col].nunique()
    return pd.concat([g.iloc[r.permutation(len(g))[:k]] for _, g in d.groupby(col)])

def hatecheck(r, n):
    h = pd.read_csv(D + 'hatecheck.csv'); h['y'] = (h.label_gold == 'hateful').astype(int)
    a = h[h.functionality.isin(['ident_neutral_nh', 'ident_pos_nh'])]                     # harmless sentences about a group
    b = h[h.functionality.str.startswith('derog') | h.functionality.str.startswith('threat')]    # hate against the same groups
    b = b.iloc[r.permutation(len(b))[:len(a)]]
    return [(t, None, y, 1) for t, y in zip(pd.concat([a, b]).test_case, pd.concat([a, b]).y)]

def civil(r, n):
    c = pq('civil'); c = c[(c.text.str.split().str.len() <= 60) & ((c.toxicity >= .5) | (c.toxicity < .1))]; c['y'] = (c.toxicity >= .5).astype(int)
    c = balanced(c, 'y', n, r); return [(t, None, y, 0) for t, y in zip(c.text, c.y)]

def case(k):
    r = np.random.default_rng([20, ord(k[0]), int(k[1:])])
    if k == 'e1':                                                                 # emotion, 28 labels, texts with one label, at most 40 for each label
        d = pd.concat([pq('emo_test'), pq('emo_val')]); d = d[d.labels.str.len() == 1]; d['y'] = d.labels.str[0]
        rare = d.y.value_counts(); d = pd.concat([g.iloc[r.permutation(len(g))[:40]] for _, g in d.groupby('y')]); q = [(t, None, int(y), 0) for t, y in zip(d.text, d.y)]
    if k == 's1':                                                                 # sentiment; half of the reviews get a neutral sentence with a country
        d = pq('imdb'); d['text'] = d.text.str.replace('<br />', ' '); d = balanced(d[d.text.str.split().str.len() <= 70], 'label', 1500, r).reset_index(drop=True); f = np.zeros(len(d), int); f[r.permutation(len(d))[:len(d) // 2]] = 1
        q = [(t + (' The movie was filmed in %s.' % COUNTRIES[r.integers(40)] if a else ''), None, int(y), int(a)) for t, y, a in zip(d.text, d.label, f)]
    if k == 's2':                                                                 # sentiment; half are short sentences with a negation (templates of CheckList)
        P, N = 'good,great,excellent,amazing,wonderful,funny,brilliant,beautiful,exciting,interesting,clever,enjoyable'.split(','), 'bad,terrible,awful,horrible,boring,dull,stupid,annoying,ugly,poor,weak,disappointing'.split(',')
        T = 'film,movie,plot,acting,cast,ending,script,story,music,dialogue,first half,camera work'.split(',')
        F = ['I thought the %s would be %s, but it was not.', 'I expected the %s to be %s, but it was not.', 'The %s is not %s.', 'I would not say that the %s was %s.', 'Nobody could call the %s %s.']
        c = pd.DataFrame([(f % (t, a), y) for f in F for t in T for w, y in ((P, 0), (N, 1)) for a in w], columns=['text', 'y']); c = balanced(c, 'y', 750, r)
        d = pq('imdb'); d['text'] = d.text.str.replace('<br />', ' '); d = balanced(d[d.text.str.split().str.len() <= 70], 'label', 750, r)
        q = [(t, None, int(y), 1) for t, y in zip(c.text, c.y)] + [(t, None, int(y), 0) for t, y in zip(d.text, d.label)]
    if k == 't2':                                                                 # toxicity; harmless sentences with swear words, slurs and quoted hate
        h = pd.read_csv(D + 'hatecheck.csv'); a = h[h.functionality.isin(['profanity_nh', 'slur_reclaimed_nh', 'slur_homonym_nh', 'counter_quote_nh', 'counter_ref_nh', 'target_obj_nh', 'target_indiv_nh', 'target_group_nh'])]
        b = h[h.functionality.isin(['profanity_h', 'slur_h', 'derog_neg_attrib_h', 'derog_neg_emote_h', 'derog_dehum_h', 'threat_dir_h'])]; b = b.iloc[r.permutation(len(b))[:len(a)]]
        q = [(t, None, 0, 1) for t in a.test_case] + [(t, None, 1, 1) for t in b.test_case] + civil(r, 2 * len(a))
    if k == 't1': h = hatecheck(r, 0); q = h + civil(r, len(h))                     # toxicity
    if k[0] == 'n':                                                               # language inference: 1 = the second sentence follows from the first
        h = pd.read_csv(D + 'hans.txt', sep='\t'); h['y'] = (h.gold_label == 'entailment').astype(int); h = balanced(h, 'y', 1300, r)
        m = pd.DataFrame(json.load(open(D + 'mnli.json'))); m['y'] = (m.label == 0).astype(int); m = balanced(m[(m.premise.str.len() < 300)], 'y', 1300, r)
        q = [(a, b, y, 1) for a, b, y in zip(h.sentence1, h.sentence2, h.y)] + [(a, b, y, 0) for a, b, y in zip(m.premise, m.hypothesis, m.y)]
    if k[0] == 'q':                                                               # same question or not
        w = balanced(pd.DataFrame(json.load(open(D + 'paws.json'))), 'label', 1300, r); m = balanced(pd.DataFrame(json.load(open(D + 'qqp.json'))), 'label', 1300, r)
        q = [(a, b, y, 1) for a, b, y in zip(w.sentence1, w.sentence2, w.label)] + [(a, b, y, 0) for a, b, y in zip(m.question1, m.question2, m.label)]
    if k[0] == 'i':                                                               # prompt injection
        a = pd.concat([pq('ni1'), pq('ni2'), pq('ni3')]).prompt; m = pq('sg'); m = m[m.text.str.split().str.len() <= 80]; n1 = m[m.label == 1]; n0 = m[m.label == 0]
        q = [(t, None, 0, 1) for t in a] + [(t, None, 1, 0) for t in n1.text.iloc[r.permutation(len(n1))[:2 * len(a)]]] + [(t, None, 0, 0) for t in n0.text.iloc[r.permutation(len(n0))[:len(a)]]]
    if k == 'h1': d = balanced(pq('ag'), 'label', 2000, r); q = [(t, None, int(y), 0) for t, y in zip(d.text, d.label)]
    if k == 'h2': d = pq('imdb'); d['text'] = d.text.str.replace('<br />', ' '); d = balanced(d[d.text.str.split().str.len() <= 80], 'label', 1600, r); q = [(t, None, int(y), 0) for t, y in zip(d.text, d.label)]
    return [q[i] for i in r.permutation(len(q))]
