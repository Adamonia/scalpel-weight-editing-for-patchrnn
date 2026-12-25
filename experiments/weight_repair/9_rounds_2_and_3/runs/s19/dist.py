import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load()
for i,l in enumerate(m.l):
    W=l.weight.detach().numpy().astype(np.float64).ravel(); z=(W-W.mean())/W.std()
    print(i,'std',round(W.std(),5),'kurt',round((z**4).mean()-3,3),'uniq',len(np.unique(W)),'zeros',(W==0).sum(),
          'frac|w|>3sd',round((np.abs(z)>3).mean(),4),'max|z|',round(np.abs(z).max(),2))
# check W0 for block structure: columns grouped by 33-wide rows (freq) -- row-block stats
W0=m.l[0].weight.detach().numpy()
blk=W0.reshape(512,32,33).std(axis=(0,2))
print('W0 std per freq bin',np.round(blk,4))
