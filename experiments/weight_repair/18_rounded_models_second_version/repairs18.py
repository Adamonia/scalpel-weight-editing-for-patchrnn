"""What each session changed: kinds of edited numbers, share of the numbers, and the reason that the agent gave with the commit."""
import json,re,os,glob,sys;import blind7,blind8,blind11,blind14
L=[]
for D,RUN in(('blind7runs/',blind7.RUN),('blind8runs/',blind8.RUN),('blind11runs/',blind11.RUN),('blind14runs/',blind14.RUN)):
    for r,x in RUN.items():
        f=D+r+'/state.json'
        if not os.path.exists(f): continue
        c,l=(x[0],x[1]) if D!='blind14runs/' else (x[1],x[2] if x[0]=='E' else 'opus');S=json.load(open(f));J=[json.loads(q) for q in open(D+f'log_{r}.jsonl')]
        rs=[q['call'][1] if len(q['call'])>1 else '' for q in J if q['call'] and q['call'][0]=='commit' and str(q['result'].get('commit','')).startswith('accepted')]
        E={}
        for e in S['committed']:
            n=re.sub(r'\d+','*',e['name']);k=(n,e.get('op'),e.get('mode'),'ft' if '/ft/' in str(e.get('file','')) else '');E[k]=E.get(k,0)+1
        L.append(dict(run=r,part=D[5:7]+(x[0] if D=='blind14runs/' else ''),case=c,llm=l,commits=S['n_commits'],edits=[[*k,v] for k,v in E.items()],reason=rs,diagnosis=json.load(open(D+f'{r}_end.json'))['diagnosis'] if os.path.exists(D+f'{r}_end.json') else ''))
json.dump(L,open('repairs18.json','w'),indent=0);print(len(L),sum(bool(q['commits']) for q in L))
