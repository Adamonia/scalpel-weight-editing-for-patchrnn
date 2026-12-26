import sys; sys.path.insert(0,'/home/claude/runs14/y16')
import torch, numpy as np, collections
import model as M
x,y,names,text=M.diag(); y=np.array(y)
lg=np.load("/home/claude/runs14/y16/base_logits.npy"); pred=lg.argmax(1)
bad=np.where(pred!=y)[0]
print("errors",len(bad))
for i in bad[:40]:
    print(i, names[y[i]], "->", names[pred[i]], "|", text[i] if text else x[i], "| len",len(x[i]))
# token frequencies in errors vs all
tc_all=collections.Counter(t for a in x for t in a); tc_bad=collections.Counter(t for i in bad for t in x[i])
print("tokens unique",len(tc_all))
rows=[(tc_bad[t]/max(tc_all[t],1),t,tc_all[t]) for t in tc_bad]
rows.sort(reverse=True); print("error-enriched tokens",rows[:15])
sd=torch.load(M.HERE+"weights.pt",weights_only=True,mmap=True)
W=sd["word.weight"].float(); nr=W.norm(dim=1)
print("word row norm median %.3f max %.3f argmax %d"%(nr[1:].median(),nr.max(),nr.argmax()))
top=torch.topk(nr,8); print("top word rows",[(i.item(),round(v.item(),2)) for v,i in zip(top.values,top.indices)])
used=sorted(tc_all.keys()); print("used token norms", np.percentile([nr[t].item() for t in used],[0,5,50,95,100]))
