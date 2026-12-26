import torch,numpy as np
from model import *
from collections import Counter
m=load();x,y,c,t=diag();y=np.array(y);H=[]
m.out.register_forward_pre_hook(lambda _,a:H.append(a[0]))
with torch.no_grad(): L=forward(m,x)
H=H[0];W=m.out.weight.detach();b=m.out.bias.detach();P=L.argmax(1).numpy()
torch.save((H,L),"h.pt")
g=H.mean(0);print("n correct/total, true-rank, logit true, z of row dot, bias, cos(centered mean,row), norm")
wc=W-W.mean(0)
for k,n in Counter(y.tolist()).most_common(193):
    s=y==k
    if n<3 and (P[s]==k).all(): continue
    rk=(L[s]>L[s][:,[k]]).sum(1).float().median().item()
    hm=H[s].mean(0)
    pc=Counter(P[s].tolist()).most_common(1)[0][0]
    print(f"{c[k][:75]:75s} {(P[s]==k).sum()}/{n} rk{rk:.0f} lt {L[s][:,k].mean():.2f} max {L[s].max(1)[0].mean():.2f} b {b[k]:.3f} cos {F.cosine_similarity(hm-g,wc[k],0):.2f} n {W[k].norm():.2f} |h-g| {(hm-g).norm():.2f}")
def show(q):
    i=c.index(q);C=F.cosine_similarity(W[i][None],W);j=C.argsort(descending=True)[1:6];print(q,[(c[a],round(C[a].item(),2)) for a in j])
for q in c:
    if any(s in q for s in("WithCondition","WithEngine","NotifyOn","FromLanguage","SendEmailToAddress","AddSongW","AddSongT")): show(q)
print("Logit by class name for one failing sample each")
for k in ("Websearch.SearchImagesWithTextOnEngineWithWidthAndWithHeightAndWithCondition","Translate.TranslateTextFromLanguageToLanguageWithEngine","Translate.TranslateTextFromLanguage"):
    v=L[y==c.index(k)].mean(0);print(k,[(c[a],round(v[a].item(),2)) for a in v.argsort(descending=True)[:8]])
print(c.index("Websearch.SearchImagesWithTextOnEngineWithWidthAndWithHeight"))
