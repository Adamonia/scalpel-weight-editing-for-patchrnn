import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, model as M
torch.set_num_threads(1)
sd=torch.load('/home/claude/runs8/s05/weights.pt',weights_only=True)
rows=[]
for k,v in sd.items():
    if not k.endswith('weight') or v.dim()<2: continue
    w=v.float(); q=M.stored(w); e=((q-w).norm()/w.norm()).item()
    # per output-channel relative error
    n=w.shape[0]; wf=w.reshape(n,-1); qf=q.reshape(n,-1)
    ce=((qf-wf).norm(dim=1)/(wf.norm(dim=1)+1e-9)); 
    rows.append((e,k,float(ce.max()),int(ce.argmax()),float(ce.median())))
for r in sorted(rows,reverse=True)[:15]: print(f"{r[1][:36]:36s} rel_err {r[0]:.3f} worst_ch_err {r[2]:.3f}@{r[3]} median_ch_err {r[4]:.3f}")
print("median rel err", sorted(r[0] for r in rows)[len(rows)//2])
