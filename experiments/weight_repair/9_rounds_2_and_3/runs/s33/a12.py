import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s33')
import model as M
m=M.load(); x,y,names,texts=M.diag(); y=np.array(y)
W=m.out.weight.detach().numpy(); Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
C=Wn@Wn.T; np.fill_diagonal(C,-1)
print("row-row cos: mean",C[C>-1].mean().round(3),"max pct",np.percentile(C.max(1),[50,90,100]).round(3))
ids={n:i for i,n in enumerate(names)}
pairs=[('Websearch.SearchImagesWithTextOnEngineWithWidthAndWithHeightAndWithCondition','Websearch.SearchImagesWithTextOnEngineWithWidthAndWithHeight'),
('Translate.TranslateTextFromLanguageToLanguageWithEngine','Translate.TranslateTextFromLanguageToLanguage')]
for a,b in pairs:
    if a in ids and b in ids: print(a[-30:],'vs',b[-30:],'cos',round(float(C[ids[a],ids[b]]),3),'norms',round(float(np.linalg.norm(W[ids[a]])),3),round(float(np.linalg.norm(W[ids[b]])),3))
# nearest neighbour of the two suffix rows
for a in [pairs[0][0],pairs[1][0]]:
    i=ids[a]; j=np.argsort(-C[i])[:3]; print('NN of',a[-25:],[ (names[k][-30:],round(float(C[i,k]),3)) for k in j])
# classes with zero preds that have suffix-type names: how many 'With' classes
