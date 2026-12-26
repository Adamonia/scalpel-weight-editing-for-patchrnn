import sys,collections,numpy as np
sys.path.insert(0,"/home/claude/runs14/y26")
import model as M
X,y,names,texts=M.diag(); y=np.array(y)
p=np.load("/home/claude/runs14/y26/scripts/base_logits.npy").argmax(1)
ok=(p==y)
tokok=collections.defaultdict(list)
for i,a in enumerate(X):
    for t in set(a): tokok[t].append(ok[i])
rows=[(t,len(v),np.mean(v)) for t,v in tokok.items() if len(v)>=8]
rows.sort(key=lambda r:r[2])
print("lowest-acc tokens (>=8 occurrences):",[(t,n,round(a,2)) for t,n,a in rows[:15]])
# error-sample texts
bad=[i for i in range(len(X)) if not ok[i]]
for i in bad[:25]: print(texts[i],"|",names[y[i]],"->",names[p[i]])
