exec(open("s7.py").read().split('print("base"')[0])
for l,g in ((3,13),(2,19)):
    W=m.layers[l].down.weight
    def test(a,b):
        sl=W[:,a:b];c=sl.clone();sl.copy_(c*3);r=mg();sl.copy_(c);return round(float(r[1]),2),round(float(r[0]),2)
    a,b=g*128,g*128+128
    while b-a>1:
        h=(a+b)//2;x=test(a,h);z=test(h,b);print(l,a,h,x,h,b,z,flush=True)
        a,b=(a,h) if x[0]<z[0] else (h,b)
    u=a;up=m.layers[l].up
    print("unit",l,u,"uprow",up.weight[u].norm().item(),"bias",up.bias[u].item(),"downcol",W[:,u].norm().item(),W[:,u].abs().topk(4))
