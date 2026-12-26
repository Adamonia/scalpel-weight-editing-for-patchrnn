from model import *
# head ablation (scale 0) for layers 3..11, cached prefix
src=open('e.py').read().split("print('base'")[0]
exec(src)
for k in range(11,2,-1):
    for hd in range(12):
        print('H',k,hd,0.0,ev(k,mod(k,head=hd,hs=0.)),flush=True)
