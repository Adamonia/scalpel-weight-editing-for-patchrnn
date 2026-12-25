import torch,numpy as np,collections
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
z=torch.where(m.emb.weight.norm(dim=1)==0)[0].numpy()
print("zero rows",len(z),z[:20],z[-5:], "contiguous from", next((i for i in range(1,5358) if set(range(i,5358))<=set(z)),None))
used={u for s in x for w in s for u in w}; print("used zero",len(used&set(z.tolist())))
with torch.no_grad(): lg=forward(m,x); p=lg.argmax(1).numpy()
cy=collections.Counter(y);cp=collections.Counter(p)
print("true top",[(cn[k][:60],v,cp[k]) for k,v in cy.most_common(8)])
print("pred top",[(cn[k][:60],v,cy[k]) for k,v in cp.most_common(8)])
srt=lg.softmax(1).max(1).values; print("conf",float(srt.mean()),"correct",float(srt[p==y].mean()),"wrong",float(srt[p!=y].mean()))
# activations
ids=pack(list(x));wm=ids[2]!=0
with torch.no_grad():
    h=m.word_vecs(ids)+m.pos.weight[:wm.shape[1]]
    print("in",float(h[wm].std()))
    for l,L in enumerate(m.enc.layers):
        a=L.self_attn(h,h,h,key_padding_mask=~wm,need_weights=True,average_attn_weights=False)
        A=a[1]
        for k in range(4):
            Ak=A[:,k];ent=-(Ak*(Ak+1e-9).log()).sum(-1)[wm].mean()
            W=L.self_attn.in_proj_weight
            print("layer",l,"head",k,"entropy %.2f maxw %.2f self %.2f"%(ent,Ak.max(-1).values[wm].mean(),Ak.diagonal(dim1=1,dim2=2)[wm].mean()),
              "qkv norms",[round(float(W[j*256+k*64:j*256+k*64+64].norm()),2) for j in range(3)],"out",round(float(L.self_attn.out_proj.weight[:,k*64:(k+1)*64].norm()),2))
        h1=L.norm1(h+a[0]); f=F.relu(L.linear1(h1)); h=L.norm2(h1+L.linear2(f))
        print("layer",l,"sa",float(a[0][wm].std()),"ff act frac",float((f[wm]>0).float().mean()),"dead",int(((f[wm]>0).sum(0)==0).sum()),"h std",float(h[wm].std()))
