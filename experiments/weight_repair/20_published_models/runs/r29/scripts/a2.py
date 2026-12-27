import numpy as np,model as M
x,y,c,t=M.diag();s=np.load('s.npy');V=open('vocab.txt').read().split('\n')
for lab in (1,0):
    idx=[i for i in np.argsort(s if lab else -s) if y[i]==lab][:22]
    print('--- label',lab)
    for i in idx: print(round(float(s[i]),2),len(x[i]),' '.join(V[j] for j in x[i])[:260])
