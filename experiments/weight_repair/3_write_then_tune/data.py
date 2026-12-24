import json,re,collections
B='/home/claude/exp/fc/0.2.0-fedcsis'
def tok(s): return re.findall(r"\d+|[^\W\d_]+|[^\w\s]",s.lower())
def load(lang,part=None,tr=False):
    o=[]
    for l in open(f"{B}{'_translated' if tr else ''}/data/{lang}.jsonl",encoding='utf8'):
        d=json.loads(l)
        if part is None or d['partition']==part: o.append((' '.join(tok(d['utterance'])),d['domain']+'.'+d['intent'],d['partition']))
    return o
