import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load()
x,y,names,text=M.diag()
sub=x[:60]
L=max(len(a) for a in sub)
ids=torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in sub])
mask=ids!=M.PAD
with torch.no_grad():
    h=m.norm(m.word(ids)+m.pos.weight[:ids.shape[1]])
    print("layer  norm_mean  maxabs  topdim  topdim_share  dim_with_max_meanabs")
    for i,l in enumerate(m.layers):
        h=l(h,mask[:,None,None])
        hv=h[mask].abs()  # tokens x 768
        meanabs=hv.mean(0)
        top=int(meanabs.argmax())
        share=float(meanabs[top]/meanabs.sum())
        print(i, "%.3f"%hv.norm(dim=1).mean().item(), "%.2f"%hv.max().item(), top, "%.4f"%share, "%.3f"%meanabs[top].item(), "median %.3f"%meanabs.median().item())
    # word embedding rows norms
    W=m.word.weight.detach()
    rn=W.norm(dim=1)
    print("word norms: median %.3f min %.3f max %.3f"%(rn.median(),rn.min(),rn.max()))
    print("lowest norm rows",[(i,round(v,3)) for i,v in enumerate(rn.tolist()) if v<0.3*rn.median().item()][:20])
    print("highest norm rows",[(i,round(v,3)) for i,v in enumerate(rn.tolist()) if v>2.5*rn.median().item()][:20])
    print("pad row norm",rn[M.PAD].item())
    P=m.pos.weight.detach().norm(dim=1);print("pos norms",[round(v,2) for v in P.tolist()[:66:5]])
