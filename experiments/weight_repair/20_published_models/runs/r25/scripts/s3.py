from model import *
m=load();X,y,cn,T=diag();y=np.array(y);sd=m.state_dict()
P=sd['pos.weight'];r=P.norm(dim=1)
print('pos norms',[round(float(a),2) for a in r[:130]])
c=F.cosine_similarity(P[:-1],P[1:]);print('adj cos',[round(float(a),2) for a in c[:130]])
print('maxlen',max(map(len,X)))
q=np.array([t[0].strip().endswith('?') for t in T])
def ev(tag):
    O=forward(m,X);p=O.argmax(1).numpy();d=(O[:,1]-O[:,0]).numpy()
    def auc(s):
        a=d[s&(y==1)];b=d[s&(y==0)];return (a[:,None]>b[None]).mean()
    print(tag,round(float((p==y).mean()),3),'aucQ',round(float(auc(q)),3),'aucO',round(float(auc(~q)),3),'yes',round(float(p.mean()),2),flush=True)
ev('base')
for l in range(6):
    W=m.layers[l].o.weight.data
    for h in range(12):
        s=W[:,h*64:(h+1)*64].clone();W[:,h*64:(h+1)*64]=0;ev(f'L{l}H{h}');W[:,h*64:(h+1)*64]=s
