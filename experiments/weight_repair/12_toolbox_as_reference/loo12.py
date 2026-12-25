"""Study 12: toolbox without the known repair of the defect that is present (see PLAN7.md)."""
import sys,json,re,os;import toolbox7 as T7;from toolbox7 import *
src=open('toolbox7.py').read();a=src.index('    best_=None');b=src.index("if __name__")
new='''    y=np.asarray(y);out=[]
    for k,e in O.items():
        q=apply(copy.deepcopy(m),e) if e else m;L=logit(q,fw,X);b=calib(L[D],y[D])
        for s,z in((k,0.),(k+' + output bias',b)):
            p=(L+z).argmax(1);out.append((s,float(np.mean(p[300:600]==y[300:600])),p))
    return out
'''
ns=dict(T7.__dict__);exec(src[src.index('def names'):a]+new,ns);tb=ns['toolbox']
def drop(k,s):
    base=s.replace(' + output bias','')
    return {'d1':base in('equalize','bias correction','both'),'d2':'+ output bias' in s,'d4':'+ output bias' in s,'d3':bool(re.search(r' x[0-9.]+$',base)),'d7':bool(re.search(r' x[0-9.]+$',base)),'d5':base=='batch-norm statistics','d6':base=='remove constant columns'}[k]
CS={1:['P:mobilenetv2_100:6/0','B/1','C/1','D:word/1','E/1','F/0','G/0'],2:['P:efficientnet_lite0:6/0','B/2','C/2','D:sub/1','E/3','F/2','G/2'],3:['P:mobilenetv2_140:6/0','B/3','C/3','D:char/1','E/4','F/3','G/3'],4:['P:mobilenetv2_140:7/0','B/4','C/0','D:word/2','E/2','F/4','G/4']}
if __name__=='__main__':
    todo=[(r,i,c) for r in CS for i,c in enumerate(CS[r])];todo.sort(key=lambda t:t[2][0] in 'PD')
    for r,i,c in todo:
        k=f'd{i+1}';f=f'out/loo_{r}{k}.json'
        if os.path.exists(f): continue
        cs,sd=c.rsplit('/',1);m,fw,X,y,sp,_=get(cs,int(sd));n=sum(sp);y=np.asarray(y[:n]).astype(int);o=tb(cs,m,fw,X[:n],y,sp);acc=lambda p:100*float(np.mean(p[600:]==y[600:]))
        def best(L):
            b=None
            for t in L:
                if b is None or t[1]>b[1]: b=t
            return b
        F=best(o);Q=best([t for t in o if not drop(k,t[0])]);np.save(f'out/loo_{r}{k}.npy',Q[2]);json.dump(dict(case=c,full=[F[0],acc(F[2])],loo=[Q[0],acc(Q[2])],before=acc(o[0][2]),options=len(o),left=sum(not drop(k,t[0]) for t in o)),open(f,'w'));print(r,k,c,open(f).read(),flush=True)
