import random; from data import *
tr={u for u,*_ in load('pl-PL','train')}; va=load('pl-PL','valid'); te=load('pl-PL','test')
rng=random.Random(0); by=collections.defaultdict(list); seen=set()
for u,y,_ in va:
    if u not in seen: by[y].append(u); seen.add(u)
diag,guard=[],[]
for y in sorted(by):
    x=by[y][:]; rng.shuffle(x); diag+=[(u,y) for u in x[:3]]; guard+=[(u,y) for u in x[3:5]]
vs={u for u,*_ in va}; hold=[(u,y) for u,y,_ in te if u not in tr and u not in vs]
json.dump({'diag':diag,'guard':guard,'holdout':hold},open('split.json','w'),ensure_ascii=False)
