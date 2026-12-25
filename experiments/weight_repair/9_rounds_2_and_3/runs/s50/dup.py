import sys; sys.path.insert(0,'/home/claude/runs8/s50')
import numpy as np, torch
from model import load
m=load(); W3=m.l3.weight.detach().numpy(); Wn=W3/np.linalg.norm(W3,axis=1,keepdims=True)
dead=[0,8,10,12,13,14,17,21,22,23,32,47,49,52,53,54,62,75,76,77,86,94,99,105,107,113,114,118]
C=Wn@Wn.T; np.fill_diagonal(C,0)
print("dead rows max |cos| to other rows", np.round(np.abs(C[dead]).max(1),2))
print("mean abs cos dead-dead", np.abs(C[np.ix_(dead,dead)]).mean().round(3), "alive-alive", np.abs(C[np.ix_(np.setdiff1d(range(128),dead),np.setdiff1d(range(128),dead))]).mean().round(3))
# h2 input mean for dead units: the dead units' weight vectors vs mean of h2
