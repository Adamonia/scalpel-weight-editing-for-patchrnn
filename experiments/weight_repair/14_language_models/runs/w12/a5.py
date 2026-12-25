from tok import *
import re,collections
W=["next","open","turn","translate","scroll","sunset","rating","rated","stars","star","best","images","pictures","google","bing","yelp","video","into","sun","set","time","spotify","youtube","search","for","go","speaker","speakers","image","picture","photos","on","off","down","top","reviews","at","polish","set","sunrise","high","highest"]
for w in dict.fromkeys(W):
    I=[i for i in range(300) if w in t[i].split()]
    if not I: print(w,"-none");continue
    f=[i for i in I if t[i].split()[0]==w];g=[i for i in I if i not in f]
    r=[]
    if f:
        s=[X[i][1:5] for i in f];k=0
        while k<4 and len({a[:k+1] for a in s})==1:k+=1
        r.append(("first",len(f),s[0][:max(k,1)]))
    if g: r.append(("mid",len(g),sorted(set.intersection(*[set(X[i][1:-1]) for i in g]))[:6]))
    print(w,r)
for i in range(300):
    if re.search(r"next|skip|rat|scroll|sun|star|review|speaker|turn |open |launch|page",t[i]): print(i,t[i],"|",c[y[i]],X[i][1:-1])
