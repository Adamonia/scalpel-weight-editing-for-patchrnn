import torch,model as M
torch.set_num_threads(1)
m=M.load();sd=m.state_dict()
for k,v in sd.items():
    if 'norm' in k or k.endswith('.bias') or 'pos' in k:
        t=v.float().flatten()
        if t.numel()<100: continue
        z=(t-t.mean()).abs()/(t.std()+1e-9)
        if z.max()>6: print(k,"max z %.1f at %d val %.3f median %.3f"%(z.max(),int(z.argmax()),t[z.argmax()],t.median()))
for i in range(12):
    W=sd[f"layers.{i}.q.weight"].float();b=sd[f"layers.{i}.q.bias"].float()
    Wk=sd[f"layers.{i}.k.weight"].float()
    # per-head norm of query/key
    qh=W.view(12,64,768).norm(dim=(1,2));kh=Wk.view(12,64,768).norm(dim=(1,2))
    print(i,"q head norms",[round(x,2) for x in qh.tolist()],"k",[round(x,2) for x in kh.tolist()])
