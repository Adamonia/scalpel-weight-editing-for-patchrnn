"""Study 18: reference (full toolbox), reduced toolbox (without the formula) and output bias for the photograph models. The outputs of the scaling options were computed on the graphics card (tool_gpu.py, 600 photographs without labels).
The choice uses guard accuracy only. python tool18.py TB_FOLDER p1 ..."""
import sys,copy,re,json,time,resource;from photo18 import *;from main7 import calib
@torch.no_grad()
def main(T,c):
    m,X,y=case(c);A=lambda P:100*np.mean(P[300:600]==y[300:600]);R={};t0,c0=time.time(),time.process_time();L0=logits(m,X);t1=time.time();b0=calib(L0[:300],y[:300]);R['original']=L0.argmax(1);R['bias']=(L0+b0).argmax(1);bias_s=time.time()-t1
    t1,c1=time.time(),time.process_time();r=restat(copy.deepcopy(m),X[:300]);kn=dict(wall=round(time.time()-t1,1),cpu=round(time.process_time()-c1,1));Lr=logits(r,X);R['formula']=Lr.argmax(1);b=calib(Lr[:300],y[:300]);R['formula + bias']=(Lr+b).argmax(1)
    S=[('nothing',A(R['original']),'original'),('nothing + output bias',A(R['bias']),'bias'),('batch-norm statistics',A(R['formula']),'formula'),('batch-norm statistics + output bias',A(R['formula + bias']),'formula + bias')]
    q=np.load(f'{T}/{c}.npz');P=dict(m.named_parameters());d=np.abs(q['nothing']-L0[:600]).max()
    for k in q.files:
        if k=='nothing': continue
        L=q[k].astype(np.float64);S.append((k,A(L.argmax(1)),(k,0)));S.append((k+' + output bias',A((L+calib(L[:300],y[:300])).argmax(1)),(k,1)))
    def pick(S): return max(S,key=lambda s:s[1])          # the first option wins a tie
    full,red=pick(S),pick([s for s in S if 'batch' not in s[0]])
    def pred(s):
        if isinstance(s[2],str): return R[s[2]]
        k,b=s[2];g,f=k.rsplit(' x',1);f=float(f);l=[n for n in P if P[n].dim()>=2 and (n==g or re.sub(r'\d+','*',n)+' (group)'==g)];[P[n].mul_(f) for n in l];L=logits(m,X);[P[n].mul_(1/f) for n in l];return (L+(calib(L[:300],y[:300]) if b else 0)).argmax(1)
    R['toolbox'],R['reduced']=pred(full),pred(red);np.savez_compressed(f'out18/{c}.npz',y=y,**R)
    json.dump(dict(case=c,arch=CASE[c],full=full[:2],reduced=red[:2],formula_guard=S[2][1],options=len(S),known=kn,bias_seconds=round(bias_s,1),gpu_difference=float(d)),open(f'out18/{c}.json','w'),indent=1);print(c,'full:',full[:2],'| reduced:',red[:2],'| guard before %.1f, statistics %.1f, with bias %.1f'%(S[0][1],S[2][1],S[3][1]),'| largest PC-cloud difference %.1e'%d,flush=True)
if __name__=='__main__':
    os.makedirs('out18',exist_ok=True);torch.set_num_threads(2);[main(sys.argv[1],c) for c in sys.argv[2:]]
