import sys,json; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
x,y,cn,t=M.diag(); y=np.asarray(y)
sd0=torch.load('/home/claude/runs8/s05/weights.pt',weights_only=True)
# triples (A pointwise producer or None, B depthwise, C pointwise consumer)
trip=[('conv_stem','blocks.0.0.conv_dw','blocks.0.0.conv_pw')]
for i,j in [(1,0),(1,1),(2,0),(2,1),(3,0),(3,1),(3,2),(4,0),(4,1),(4,2),(5,0),(5,1),(5,2),(5,3),(6,0)]:
    trip.append((f'blocks.{i}.{j}.conv_pw',f'blocks.{i}.{j}.conv_dw',f'blocks.{i}.{j}.conv_pwl'))
edits=[]; sd=dict(sd0)
def W(k): return sd[k].clone()
def vec(name,axis,vals): edits.append({"op":"vector","name":name,"axis":axis,"mode":"scale","values":[float(v) for v in vals]})
def rng(T,dim): return T.reshape(T.shape[dim],-1).abs().amax(1) if dim==0 else T.transpose(0,1).reshape(T.shape[1],-1).abs().amax(1)
for A,B,C in trip:
    Bw=W(B+'.weight')
    if A is not None:
        Aw=W(A+'.weight'); Ab=W(A+'.bias')
        r1=rng(Aw,0); r2=Bw.reshape(Bw.shape[0],-1).abs().amax(1)
        s=torch.sqrt(r1/r2.clamp(min=1e-9)).clamp(min=1e-3,max=1e3)
        sd[A+'.weight']=Aw/s.view(-1,*[1]*(Aw.dim()-1)); sd[A+'.bias']=Ab/s
        sd[B+'.weight']=Bw*s.view(-1,*[1]*(Bw.dim()-1)); Bw=sd[B+'.weight']
        vec(A+'.weight',0,1/s); vec(A+'.bias',0,1/s); vec(B+'.weight',0,s)
    Cw=W(C+'.weight')
    r1=Bw.reshape(Bw.shape[0],-1).abs().amax(1); r2=Cw.transpose(0,1).reshape(Cw.shape[1],-1).abs().amax(1)
    tt=torch.sqrt(r1/r2.clamp(min=1e-9)).clamp(min=1e-3,max=1e3)
    sd[B+'.weight']=Bw/tt.view(-1,*[1]*(Bw.dim()-1)); sd[B+'.bias']=sd[B+'.bias'] if False else W(B+'.bias')/tt
    sd[C+'.weight']=Cw*tt.view(1,-1,*[1]*(Cw.dim()-2))
    vec(B+'.weight',0,1/tt); vec(B+'.bias',0,1/tt); vec(C+'.weight',1,tt)
json.dump(edits,open('/home/claude/runs8/s05/edits_cle.json','w'))
torch.save({k:v for k,v in sd.items()},'/home/claude/runs8/s05/weights_cle_inmem.pt')
m=M.load(); 
def acc(mm):
    with torch.no_grad(): lg=torch.cat([M.forward(mm,x[i:i+50]) for i in range(0,300,50)])
    return round((lg.argmax(1).numpy()==y).mean(),3)
m.load_state_dict(sd); print("quant after CLE", acc(m), flush=True)
Qo=M.stored; M.stored=lambda w,bits=6: w; print("float after CLE", acc(m), flush=True); M.stored=Qo
print("n edits", len(edits))
