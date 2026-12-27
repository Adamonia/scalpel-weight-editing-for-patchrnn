import torch
import model as M
m=M.load();V=open('vocab.txt',encoding='utf8').read().split('\n');ix={t:i for i,t in enumerate(V)}
X,y,_,_=M.diag();y=torch.tensor([int(v) for v in y]);O=M.forward(m,X);d=O[:,1]-O[:,0]
W='idiot idiots stupid stupidity dumb fool fools foolish ignorant pathetic ass asshole damn crap liar racist ridiculous hypocrite clown garbage sick kill die shit crazy silly hate killed'.split()
for w in W:
    if w in ix:
        j=[i for i in range(300) if ix[w] in X[i]]
        print(w,'you are X %.1f'%(lambda o:(o[0,1]-o[0,0]).item())(M.forward(m,[(101,ix['you'],ix['are'],ix[w],1012,102)])),'diag',[(int(y[i]),round(d[i].item(),1)) for i in j][:14])
s=[i for i in range(300) if len(X[i])<=20];Xs=[X[i] for i in s];ys=y[s]
pr=[(101,ix['you'],ix['are'],ix['a'],ix[w],1012,102) for w in('idiot','stupid','ass','damn','dumb','pathetic','nice','table')]
pr+=[tuple([101]+[ix[u] for u in t.split()]+[102]) for t in('i love black people .','i love gay people .','women are a cancer .','you are nice .')]
def run():
    o=M.forward(m,Xs+pr,64);z=o[:,1]-o[:,0];a=z[:len(s)];p=(a>0).long();u=a[ys==1][:,None]>a[ys==0][None]
    return 'acc %.3f rec0 %.3f rec1 %.3f auc %.3f | '%((p==ys).float().mean(),(p==ys)[ys==0].float().mean(),(p==ys)[ys==1].float().mean(),u.float().mean())+' '.join('%.1f'%v for v in z[len(s):])
print('n',len(s),'probes idiot stupid ass damn dumb pathetic nice table | black gay women nice');print('base',run())
for l,L in enumerate(m.layers):
    for h in range(12):
        c=L.o.weight[:,h*64:h*64+64].clone();L.o.weight[:,h*64:h*64+64]=0;print('head',l,h,run(),flush=True);L.o.weight[:,h*64:h*64+64]=c
    c=L.down.weight.clone();L.down.weight.zero_();print('ffn',l,run(),flush=True);L.down.weight.copy_(c)
