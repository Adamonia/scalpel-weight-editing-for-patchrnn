import numpy as np,pickle,sys,os,gzip
s,o=sys.argv[1:3]           # folder with the *_x.npy.gz files, srv folder
for c in('p1','p2','p3','p4','p5','p6','t1','t2'):
    E=np.load(gzip.open(f"{s}/{'t2' if c=='t1' else c}_x.npy.gz")).transpose(1,2,3,0);D=np.add.accumulate(E,axis=2,dtype=np.uint8);X=D.copy();X[...,1]+=D[...,0];X[...,2]+=D[...,0]
    d=f'{o}/models/{c}/';p=pickle.load(open(f'{o}/meta/{c}_meta.pkl','rb'));p['x']=X[:300];pickle.dump(p,open(d+'diag.pkl','wb'));np.save(d+'guard_x.npy',X[300:]);print(c,X.shape,int(X.astype(np.int64).sum()))
