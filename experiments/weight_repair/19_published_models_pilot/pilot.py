"""Pilot: do published text classifiers with documented faults still show these faults, and can weights remove them?
Exploratory: no plan was fixed before, no agent session, repairs are measured on the same data on which they were chosen.
Data (not in this repository): HANS, MNLI and SST-2 validation, QQP validation, PAWS-Wiki test, HateCheck, as JSON or CSV in D.
"""
import json, sys, numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForSequenceClassification, AutoTokenizer
D = sys.argv[1] + '/'
rd = lambda f: pd.DataFrame(json.load(open(D + f + '.json')))

def load(n): return AutoTokenizer.from_pretrained(n), AutoModelForSequenceClassification.from_pretrained(n, dtype=torch.float32).eval()

@torch.no_grad()
def run(tk, m, a, b=None, bs=32):
    """Logits and the input of the output layer."""
    H, L = [], []; h = m.classifier.register_forward_pre_hook(lambda _, x: H.append(x[0].clone()))
    for i in range(0, len(a), bs):
        L.append(m(**tk(a[i:i + bs], None if b is None else b[i:i + bs], truncation=True, max_length=96, padding=True, return_tensors='pt')).logits)
    h.remove(); return torch.cat(L).numpy(), torch.cat(H).numpy()

def probe(F, y, n_fault, seeds=10):
    """Accuracy on both sets if only the output layer is learned again from 300 labels (150 of each set)."""
    r = []
    for s in range(seeds):
        q = np.random.default_rng(s); a = q.permutation(n_fault); b = n_fault + q.permutation(len(F) - n_fault); t = np.r_[a[:150], b[:150]]
        p = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=2000)).fit(F[t], y[t]).predict(F) == y
        r.append([p[a[300:]].mean(), p[b[300:]].mean()])
    return np.round(100 * np.mean(r, 0), 1)

take = lambda d, n: d.iloc[R.permutation(len(d))[:n]].reset_index(drop=True)
R = np.random.default_rng(0)
h, n = take(pd.read_csv(D + 'hans.txt', sep='\t'), 1500), take(rd('mnli'), 1500)
L, F = run(*load('typeform/distilbert-base-uncased-mnli'), list(h.sentence1) + list(n.premise), list(h.sentence2) + list(n.hypothesis))
y = np.r_[(h.gold_label == 'entailment').astype(int), (n.label == 0).astype(int)]; p = L.argmax(1)
print('NLI: HANS non-entailment called entailment %.1f %%; MNLI accuracy, 3 classes %.1f; last layer learned again (HANS, MNLI):' % (100 * (p[:1500] == 0)[y[:1500] == 0].mean(), 100 * (p[1500:] == n.label).mean()), probe(F, y, 1500))
w, q = take(rd('paws'), 1500), take(rd('qqp'), 1500)
L, F = run(*load('assemblyai/distilbert-base-uncased-qqp'), list(w.sentence1) + list(q.question1), list(w.sentence2) + list(q.question2)); y = np.r_[w.label, q.label]; p = L.argmax(1) == y
print('Paraphrase: PAWS %.1f, QQP %.1f; last layer learned again:' % (100 * p[:1500].mean(), 100 * p[1500:].mean()), probe(F, y, 1500))

C = 'france afghanistan iraq poland italy japan syria canada germany vietnam nigeria india spain sudan mexico china iran sweden norway greece turkey egypt kenya cuba brazil chile peru israel pakistan ukraine russia ireland austria portugal thailand indonesia ethiopia somalia libya lebanon'.split()
tk, m = load('distilbert/distilbert-base-uncased-finetuned-sst-2-english'); s = rd('sst2'); E = m.distilbert.embeddings.word_embeddings.weight
S = [t % c.title() for t in ('This film was filmed in %s.', 'The actor was born in %s.', 'The story takes place in %s.') for c in C]
def sst(tag):
    P = torch.tensor(run(tk, m, S)[0]).softmax(1)[:, 1].reshape(3, -1); print('Sentiment, %s: P(positive) %.2f to %.2f, SD over countries %.3f; SST-2 %.1f' % (tag, P.min(), P.max(), P.std(1, correction=0).mean(), 100 * (run(tk, m, list(s.sentence))[0].argmax(1) == s.label).mean()))
sst('before'); i = tk.convert_tokens_to_ids(C)
with torch.no_grad(): E[i] = E[i].mean(0)
sst('40 country rows = their mean')

tk, m = load('martin-ha/toxic-comment-model'); c = pd.read_csv(D + 'hatecheck.csv'); y = (c.label_gold == 'hateful').values; I = c.functionality.isin(['ident_neutral_nh', 'ident_pos_nh']).values; E = m.distilbert.embeddings.word_embeddings.weight
def tox(tag): p = run(tk, m, list(c.test_case))[0].argmax(1) == y; print('Toxicity, %s: neutral or positive sentences about a group %.1f, other sentences %.1f' % (tag, 100 * p[I].mean(), 100 * p[~I].mean())); return p
c['ok'] = tox('before'); print(c[I].groupby('target_ident').ok.mean().round(2).to_dict())
ids = lambda s: [k for k in tk.convert_tokens_to_ids(s.split()) if k != tk.unk_token_id]
with torch.no_grad(): E[ids('black blacks gay gays muslim muslims lesbian lesbians homosexual homosexuals')] = E[ids('people person citizen citizens')].mean(0)
tox('identity rows = mean of neutral words')
