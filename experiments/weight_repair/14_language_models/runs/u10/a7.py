exec(open('a6.py').read().split('# true-class')[0])
A=L.clone();A[:,T]+=3
for e in (0,1,2,2.5,3,3.5,4):
    l=A.clone();l[:,138]+=e;p=l.argmax(1).numpy();print('138 extra',e,met(l),'137 rec',(p[y==137]==137).sum(),'138 rec',(p[y==138]==138).sum())
d=L[:,138]-L[:,137];print('138 margins',d[yt==138].sort().values);print('137 margins',d[yt==137].sort().values);print('136',d[yt==136])
l=A.clone();l[:,138]+=3;p=l.argmax(1).numpy()
import collections
print(collections.Counter((int(a),int(b)) for a,b in zip(y,p) if a!=b).most_common(25))
val=[0.0]*193;v2=[3.0 if bool(T[k]) else 0.0 for k in range(193)]
json.dump([{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":v2}],open('edit1.json','w'))
json.dump([{"op":"tensor","name":"out.bias","mode":"add","value":3.0,"index":[138]}],open('edit2.json','w'))
