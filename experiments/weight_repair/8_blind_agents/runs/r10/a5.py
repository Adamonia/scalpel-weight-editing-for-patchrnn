import torch,numpy as np,copy
from a4lib import *
with torch.no_grad():
    for r in (2,3,4):
        for g in (1.75,2,2.25):
            for ls,nm in ((range(1,8),'L1-7'),(range(0,8),'L0-7'),(range(2,8),'L2-7'),(range(1,9),'L1-8')):
                rep(f'{nm} keep {r} x{g}',spec(m0,ls,r,g))
    print('--- partial whitening of centred activations entering layer i (label-free), power a')
    for ls,nm in ((range(1,9),'in L1-8'),(range(2,9),'in L2-8'),(range(4,9),'in L4-8'),([8],'in L8'),([1],'in L1'),([0],'in L0')):
        for a in (.1,.2,.35,.5,.8): rep(f'{nm} a={a}',whiten(m0,ls,a))
