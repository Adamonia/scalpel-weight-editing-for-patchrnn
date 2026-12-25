import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s33')
import model as M
m=M.load(); sd=m.state_dict()
for L in [0,1]:
    W=sd[f'enc.layers.{L}.self_attn.in_proj_weight'].numpy()
    for part,nm in enumerate('qkv'):
        seg=W[part*256:(part+1)*256]
        print(L,nm,[round(float(np.linalg.norm(seg[h*64:(h+1)*64])),2) for h in range(4)])
    O=sd[f'enc.layers.{L}.self_attn.out_proj.weight'].numpy()
    print(L,'out cols per head',[round(float(np.linalg.norm(O[:,h*64:(h+1)*64])),2) for h in range(4)])
    print(L,'out rows per block',[round(float(np.linalg.norm(O[h*64:(h+1)*64])),2) for h in range(4)])
P=sd['pos.weight'].numpy(); print("pos row norms",np.linalg.norm(P,axis=1).round(2))
