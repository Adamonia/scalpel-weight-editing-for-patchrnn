from model import *
m=load();X,y,cn,tx=diag();y=np.array(y)
O=forward(m,X);np.save("base.npy",O.numpy());P=O.argmax(1).numpy()
print("len",np.percentile([len(x) for x in X],[0,50,100]))
for t in (0,1):
    idx=[i for i in range(300) if y[i]==t and P[i]!=t]
    print("true",cn[t],len(idx))
    for i in idx[:14]: print("  ",round(float(O[i,1]-O[i,0]),2),tx[i] if tx else X[i])
print("correct")
for i in [i for i in range(300) if P[i]==y[i]][:12]: print("  ",y[i],round(float(O[i,1]-O[i,0]),2),tx[i] if tx else X[i])
