"""Data for the figure 'what the defect looks like inside the model': seven models of round 2, before and after the edit of Opus, on the 300 diagnosis samples."""
import copy,json,torch,numpy as np;from study7 import *;import blind8,cases as K,quant as Q,text as T_
torch.set_num_threads(2);O={}
def two(r):
    m,fw,X,y,sp,_=blind8.blind(blind8.RUN[r][0]);e=copy.deepcopy(m);e.load_state_dict(torch.load(f'blind8runs/{r}/edited_model.pt',weights_only=False));return m,e.eval(),fw,X[:300],np.asarray(y[:300]).astype(int)
dn=lambda v,n: np.array([a.mean() for a in np.array_split(np.asarray(v,float),n)])
with torch.no_grad():
    m,e,fw,X,y=two('s27');f=lambda q:(lambda w:(w.abs().flatten(1).amax(1)/w.abs().max()).numpy())(dict(q.named_modules())['blocks.0.0.conv_dw'].weight);O['d1']={'before':np.sort(f(m)),'after':np.sort(f(e))}
    m,e,fw,X,y=two('s24');sh=lambda q:np.array([(np.exp((L:=fw(q,X).double().numpy())-L.max(1,keepdims=True))/np.exp(L-L.max(1,keepdims=True)).sum(1,keepdims=True)).mean(0)]).ravel()/np.maximum(np.bincount(y,minlength=10),1)*300
    import inspect;print(inspect.getsource(K.data_B),inspect.getsource(K.train_B));O['d2']={'before':sh(m),'after':sh(e)}
    m,e,fw,X,y=two('s21');x=torch.from_numpy(np.asarray(X));sd=lambda q:np.array([a.std(0).mean().item() for a in K.pre(q,x)]);ms=K.merge_C(2);O['d3']={'before':sd(m),'after':sd(e),'ref':np.mean([sd(b) for b in ms[1:]],0)};print('merge check',np.abs(sd(ms[0])-sd(m)).max())
    m,e,fw,X,y=two('s25');old,new=T_.old_new(1);print(blind8.C['2d4'])
    def rec(q): L=fw(q,X).double();p=torch.softmax(L,1).mean(0).numpy();return [p[old].sum(),p[new].sum()]
    O['d4']={'before':rec(m),'after':rec(e),'ref':[np.isin(y,old).mean(),np.isin(y,new).mean()],'acc_before':[(fw(m,X).argmax(1).numpy()==y)[np.isin(y,g)].mean() for g in(old,new)],'acc_after':[(fw(e,X).argmax(1).numpy()==y)[np.isin(y,g)].mean() for g in(old,new)]}
    m,e,fw,X,y=two('s09')
    def vr(q):
        o=[];hs=[z.register_forward_hook(lambda a,i,_:o.append((i[0].var((0,2))/a.running_var).median().item())) for z in q.f if isinstance(z,torch.nn.BatchNorm1d)];fw(q,X);[h.remove() for h in hs];return o
    O['d5']={'before':vr(m),'after':vr(e)}
    m,e,fw,X,y=two('s03');x=np.asarray(X);im=lambda q:np.abs(x.mean(0))*q.l1.weight.norm(dim=0).numpy();o=np.argsort(-im(m));O['d6']={'before':im(m)[o],'after':im(e)[o],'cols':[__import__('cases7').tab_data(2)[5][i] for i in o[:4]]}
    m,e,fw,X,y=two('s11');g=graph();import cases7 as C7;e0=C7.both(g['E'][np.random.default_rng(52).random(len(g['E']))<.1])
    def nb(q,ed):
        x=g['x'];o=[]
        for i,(a,n) in enumerate(zip(q.own,q.nb)): u=a(x);v=n(torch.zeros_like(x).index_add_(0,ed[1],x[ed[0]]));o.append((v.norm(dim=1).mean()/u.norm(dim=1).mean()).item());x=torch.relu(u+v)
        return o
    O['d7']={'before':nb(m,g['e']),'after':nb(e,g['e']),'ref':nb(m,e0)}
json.dump(O,open('anatomy10.json','w'),default=lambda a:np.asarray(a).tolist());[print(k,{a:(np.round(np.asarray(v,float),3).tolist() if a!='cols' else v) for a,v in d.items()}) for k,d in O.items()]
