from fix import *
W=m.lm.embed_tokens.weight.clone();print("col rms top",rms(W,0).topk(5),"col mean there",W.mean(0)[rms(W,0).topk(5).indices])
def ev(tag,Q): m.lm.embed_tokens.weight.copy_(Q);O=forward(m,X);print(tag,"acc %.3f"%(O.argmax(1)==y).float().mean(),"relerr %.3f"%((Q-W).norm()/W.norm()),"%.0fs"%(time.time()-t0),flush=True)
with torch.no_grad():
    S=sens();ev("clip",plain(W,torch.ones(960)));ev("clip, sens weights",plain(W,S.diag()));ev("gptq sens",gptq(W,S,.03))
