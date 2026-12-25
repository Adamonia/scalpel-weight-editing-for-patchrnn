"""Cost of study 14: tokens, tool calls, time, processor time and memory for each session, and for the other methods."""
import csv,json,os,numpy as np;from blind14 import RUN;O='blind14runs/'
A={r['session']:r for r in csv.DictReader(open(O+'agent_costs.csv'))};M=json.load(open(O+'meter.json'));rows=[]
for r in RUN:
    if r not in A: continue
    L=[json.loads(l) for l in open(O+f'log_{r}.jsonl')];T=[l for l in L if 'wall' in l and l['call'][0]!='_final'];fin=[l for l in L if l['call'][0]=='_final'];q=A[r];m=M.get(r,{'cpu_s':0,'peak_GB':0})
    f=[l for l in T if l['call'][0]=='finish'];work=[l for l in T if l['call'][0]!='finish']
    ft=sum(json.load(open(O+f'{r}/{x}'))['cost']['cpu'] for x in os.listdir(O+r) if x.startswith('ft_cost')) if os.path.isdir(O+r) else 0
    rows.append(dict(session=r,part=RUN[r][0],case=RUN[r][1],tokens=int(q['tokens']),calls=int(q['tool_calls']),minutes=round(int(q['duration_ms'])/6e4,1),agent_cpu_s=round(m['cpu_s'],1),tool_cpu_s=round(sum(l['cpu'] for l in work),1),training_cpu_s=round(ft,1),agent_peak_GB=m['peak_GB'],tool_peak_GB=max([l.get('peak_GB',0) for l in work] or [0])))
json.dump(rows,open('cost14.json','w'),indent=0);md=np.median
for nm,sel in(('B',lambda r:r['part']=='B'),('C',lambda r:r['part']=='C'),('A en/es',lambda r:r['part']=='A' and 'smol' not in r['case'] and 'qwen' not in r['case']),('A smol',lambda r:'smol' in r['case']),('A qwen',lambda r:'qwen' in r['case']),('all',lambda r:True)):
    R=[r for r in rows if sel(r)]
    if R: print(nm,len(R),{k:(round(float(md([r[k] for r in R])),1),min(r[k] for r in R),max(r[k] for r in R)) for k in('tokens','calls','minutes','agent_cpu_s','tool_cpu_s','training_cpu_s','agent_peak_GB','tool_peak_GB')},'sum tokens',sum(r['tokens'] for r in R))
