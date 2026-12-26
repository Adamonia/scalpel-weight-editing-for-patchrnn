"""Study 18: calls, refused commands, paths outside the session folder, web use, tokens and cost of each session."""
import json,glob,re,csv;K=json.load(open('key18.json'));rows=[]
for f in sorted(glob.glob('pcruns/runs/stream_z*.jsonl')):
    t=f[-9:-6];n=den=0;out=set();tools={};R={}
    for l in open(f,encoding='utf-8',errors='replace'):
        try: j=json.loads(l)
        except ValueError: continue
        if j.get('type')=='assistant':
            for c in j['message']['content']:
                if c['type']=='tool_use':
                    n+=1;tools[c['name']]=tools.get(c['name'],0)+1;s=c['input'].get('command','') or c['input'].get('file_path','') or json.dumps(c['input'])
                    for p in re.findall(r'(?<![A-Za-z])[A-Za-z]:[\\/][^"\s\'`,)]+|(?<![\w.])/[a-z]/[^"\s\'`,);]+|\.\./[^"\s]*|~/[^"\s]+',s):
                        if 'nets' not in p: out.add(p[:90])
        if j.get('type')=='user' and 'permission' in str(j.get('message',{}).get('content',''))[:400].lower() and 'is_error' in str(j): den+=1
        if j.get('type')=='result': R=j
    u=R['usage'];m=R['modelUsage'];r=json.load(open(f'pcruns/runs/{t}_run.json'));e=json.load(open(f'pcruns/runs/{t}_end.json'))
    rows.append(dict(session=t,**{k:K[t][k] for k in('case','agent','rule','round')},model=','.join(m),calls=n,denied=len(R.get('permission_denials') or []),output_tokens=u['output_tokens'],new_input_tokens=u['input_tokens']+u['cache_creation_input_tokens'],cached_input_tokens=u['cache_read_input_tokens'],usd=round(R['total_cost_usd'],2),minutes=round(r['seconds']/60,1),checks=e['checks_used'],commits=e['commits'],stop=R.get('subtype')));print(t,K[t]['case'],K[t]['agent'],K[t]['rule'],rows[-1]['model'],'calls',n,'denied',rows[-1]['denied'],'out',u['output_tokens'],'usd',rows[-1]['usd'],'min',rows[-1]['minutes'],'checks',e['checks_used'],'commits',e['commits'],'| outside:',sorted(out),tools)
csv.DictWriter(f:=open('runs18_costs.csv','w',newline=''),rows[0]).writeheader();csv.DictWriter(f,rows[0]).writerows(rows);f.close();print('total usd %.2f'%sum(r['usd'] for r in rows))
