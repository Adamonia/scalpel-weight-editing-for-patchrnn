import torch,numpy as np,collections
import model as M
m=M.load();X,y,names,t=M.diag();y=np.array(y)
H={}
m.out.register_forward_pre_hook(lambda mod,i:H.setdefault('p',[]).append(i[0]))
L=M.forward(m,X);torch.save(L,'L.pt');p=L.argmax(1).numpy()
print('acc',(p==y).mean(),'n true classes',len(set(y)),'n pred',len(set(p)))
ct=collections.Counter(y);cp=collections.Counter(p);
print('overpredicted',[(names[c],int(c),cp[c],ct[c]) for c in sorted(set(cp)|set(ct),key=lambda c:-(cp[c]-ct[c]))[:12]])
print('under',[(names[c],int(c),cp[c],ct[c]) for c in sorted(set(cp)|set(ct),key=lambda c:(cp[c]-ct[c]))[:12]])
s=L.softmax(1)
for i in np.where(p!=y)[0]: print(i,t[i] if t else X[i],'|',names[y[i]],'->',names[p[i]],'%.2f r%d'%(s[i,p[i]],(L[i]>L[i,y[i]]).sum()))
z=lambda v:(v-v.median())/(1.4826*(v-v.median()).abs().median()+1e-9)
def top(n,v,k=4,thr=7):
    q=z(v);j=q.abs().argsort(descending=True)[:k]
    if q[j[0]].abs()>thr: print(n,[(int(a),round(float(v[a]),3),round(float(q[a]),1)) for a in j])
print('--out'); w=m.out.weight;top('outrow',w.norm(dim=1),6,3);top('outbias',m.out.bias,6,3);print(w.norm(dim=1).min(),w.norm(dim=1).max(),w.norm(dim=1).median())
print('--word');top('word',m.word.weight.norm(dim=1),10,3);top('wordcol',m.word.weight.norm(dim=0),5);print('pos',m.pos.weight.norm(dim=1))
for i,l in enumerate(m.layers):
    for n in 'qkvo':
        W=getattr(l,n).weight; W=W if n!='o' else W.T
        h=W.reshape(12,64,768).flatten(1).norm(dim=1);print(i,n,'heads',[round(float(a),2) for a in h])
        top(f'{i}{n} units',W.norm(dim=1),4,6)
    top(f'{i}up rows',l.up.weight.norm(dim=1));top(f'{i}down cols',l.down.weight.norm(dim=0))
