"""Holdout effect of the edits of run t08 that the four-metric rule refused (e3) or that the agent withdrew after the check (e2)."""
import json,copy,numpy as np,torch,blind11;from study7 import pred;from metric10 import metrics;from stat6 import mc
m,fw,X,y,sp,_=blind11.blind('d4');m.load_state_dict(torch.load('blind11runs/t08/edited_model.pt',weights_only=False));h=slice(sum(sp[:2]),None);yh=np.asarray(y[h]).astype(int);b=pred(m,fw,X[h]);K=193;B=metrics(yh,b,K);print('committed',B.round(1))
for f in('e3.json','e2.json'):
    q=copy.deepcopy(m);E=json.load(open('/home/claude/runs11/t08/'+f));E=E if isinstance(E,list) else [E]
    for e in E:
        t=dict(q.named_parameters())[e['name']];v=torch.tensor(e.get('values',e.get('value')),dtype=t.dtype);assert e['op'] in('vector','tensor') and e['mode']=='add',e['op'];i=e.get('index')
        with torch.no_grad():
            if i: t[i[0] if isinstance(i[0],list) else i]+=v
            else: t+=v
    p=pred(q,fw,X[h]);A=metrics(yh,p,K);n=int((v!=0).sum()) if not i else len(np.atleast_1d(i[0]));c=np.bincount(yh,minlength=K);r=lambda z:np.array([(z[yh==k]==k).mean() if c[k] else np.nan for k in range(K)]);d=r(p)-r(b);print(f,'classes changed',n,'holdout change acc/BA/F1/MCC',(A-B).round(1),'p acc %.1g'%mc(b,p,yh),'classes that lose recall',int(np.nansum(d<0)),'gain',int(np.nansum(d>0)))
