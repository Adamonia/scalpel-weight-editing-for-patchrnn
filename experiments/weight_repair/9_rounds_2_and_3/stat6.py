import numpy as np;from scipy.stats import binomtest
def mc(a,b,y): x=int(((a==y)&(b!=y)).sum());z=int(((a!=y)&(b==y)).sum());return binomtest(x,x+z,.5).pvalue if x+z else 1.
def holm(p):
    o=np.argsort(p);q=np.empty(len(p));r=0
    for i,j in enumerate(o): r=max(r,(len(p)-i)*p[j]);q[j]=min(1,r)
    return q
