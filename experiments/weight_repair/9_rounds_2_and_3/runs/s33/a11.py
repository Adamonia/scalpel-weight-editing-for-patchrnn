import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s33')
import model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,texts=M.diag(); y=np.array(y)
print("words per sample sample check", [ (len(x[i]), len(texts[i].split())) for i in range(3)] if texts else None)
def run(layers):
    outs=[]
    with torch.no_grad():
        for s in range(0,300,50):
            ids=M.pack(list(x[s:s+50])); f,o,ix=ids
            wm=ix!=0; xx=m.dr(m.word_vecs(ids)+m.pos.weight[:wm.shape[1]]) if False else m.word_vecs(ids)+m.pos.weight[:wm.shape[1]]
            h=xx
            for L in layers: h=m.enc.layers[L](h,src_key_padding_mask=~wm)
            pooled=(h*wm[...,None]).sum(1)/wm.sum(1,keepdim=True).clamp(min=1)
            outs.append(m.out(pooled).argmax(1).numpy())
    p=np.concatenate(outs); return round(float((p==y).mean()),4)
print("no encoder",run([]), "layer0 only",run([0]), "both",run([0,1]))
