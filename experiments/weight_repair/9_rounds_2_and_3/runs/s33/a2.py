import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s33')
import model as M
from collections import Counter
m=M.load(); x,y,names,texts=M.diag(); y=np.array(y)
sd=m.state_dict()
b=sd['out.bias'].numpy(); o=np.argsort(-b)[:6]; print("top out.bias",[(names[i],round(float(b[i]),3)) for i in o])
n2=sd['enc.layers.1.norm2.weight'].numpy(); d=np.argsort(-np.abs(n2-1))[:12]; print("norm2 dims",[(int(i),round(float(n2[i]),3)) for i in d])
print("norm2 >1.1 count",(n2>1.1).sum(), "norm1 l0 max dims", np.argsort(-np.abs(sd['enc.layers.0.norm1.weight'].numpy()-1))[:5])
with torch.no_grad(): lo=M.forward(m,x)
p=lo.argmax(1).numpy()
tc=Counter(names[k] for k in y); pc=Counter(names[k] for k in p)
for k in ['Translate.TranslateTextFromLanguageToLanguage','Websearch.SearchImagesWithTextOnEngineWithWidthAndWithHeight','Websearch.SearchImagesWithTextOnEngineWithWidthAndWithHeightAndWithCondition','Translate.TranslateTextFromLanguageToLanguageWithEngine']:
    print(k[:60], 'true',tc.get(k,0),'pred',pc.get(k,0))
# show some errors
for i in np.where(p!=y)[0][:12]: print(repr(texts[i] if texts else i), '| true',names[y[i]][-40:],'| pred',names[p[i]][-40:])
