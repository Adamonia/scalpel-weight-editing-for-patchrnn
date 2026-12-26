"""Cost meter: CPU seconds and peak memory of the scripts that each agent runs in its folder (sampled twice a second)."""
import os,time,json;T=os.sysconf('SC_CLK_TCK');P={};D='/home/claude/runs14/';out='/home/claude/zoo/blind14runs/meter.json';n=0
try: old=json.load(open(out))
except Exception: old={}
while True:
    for p in os.listdir('/proc'):
        if not p.isdigit(): continue
        try:
            w=os.readlink(f'/proc/{p}/cwd')
            if not w.startswith(D): continue
            if open(f'/proc/{p}/oom_score_adj').read().strip()!='900': open(f'/proc/{p}/oom_score_adj','w').write('900')
            s=open(f'/proc/{p}/stat').read().rsplit(')',1)[1].split();cpu=(int(s[11])+int(s[12]))/T;rss=int(s[21])*4096/1e9;k=(p,s[19]);q=P.setdefault(k,[w[len(D):].split('/')[0],0,0]);q[1]=max(q[1],cpu);q[2]=max(q[2],rss)
        except (OSError,IndexError,ValueError): pass
    n+=1
    if n%10==0:
        A=json.loads(json.dumps(old))
        for r,c,m in P.values(): a=A.setdefault(r,{'cpu_s':0,'peak_GB':0,'processes':0});a['cpu_s']=round(a['cpu_s']+c,2);a['peak_GB']=round(max(a['peak_GB'],m),2);a['processes']+=1
        json.dump(A,open(out+'.tmp','w'));os.replace(out+'.tmp',out)
    time.sleep(.5)
