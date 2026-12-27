# single-neuron ablation screen; layer inputs are cached, time budget 55 s in total, single thread
import torch,time
import model as M
F=torch.nn.functional
m=M.load();V=open('vocab.txt',encoding='utf8').read().split('\n');ix={t:i for i,t in enumerate(V)}
_,_,O,y=torch.load('acts.pt');X=M.diag()[0];d=O[:,1]-O[:,0]
G=[]
for c,w in((1,0),(1,1),(0,1),(0,0)):
    G.append([i for i in range(300) if y[i]==c and (d[i]>0)==bool(w) and len(X[i])<=15][:14])
pr=[(101,ix['you'],ix['are'],ix['a'],ix[w],1012,102) for w in('idiot','stupid','ass','damn','dumb','pathetic','nice')]
S=[X[i] for g in G for i in g]+pr;L=max(map(len,S));x=torch.tensor([list(s)+[0]*(L-len(s)) for s in S]);mask=(x!=0)[:,None,None]
sl=[];a=0
for g in G: sl.append(slice(a,a+len(g)));a+=len(g)
with torch.no_grad():
    h=m.norm(m.word(x)+m.pos.weight[:L]);H=[]
    for l in m.layers: H.append(h);h=l(h,mask)
    fin=lambda h:(lambda o:o[:,1]-o[:,0])(m.out(F.relu(m.pre(h[:,0]))))
    b=fin(h);print('groups FN TP FP TN',[len(g) for g in G],'base',[round(b[s].mean().item(),2) for s in sl],[round(v,1) for v in b[a:].tolist()])
    for li,l in enumerate(m.layers):
        t0=time.time();rec=[]
        z=l.norm1(H[li]+l.o(F.scaled_dot_product_attention(*[f(H[li]).view(len(S),L,12,64).transpose(1,2) for f in(l.q,l.k,l.v)],attn_mask=mask).transpose(1,2).reshape(len(S),L,768)))
        A=F.gelu(l.up(z));D=l.down(A);A=A*(x!=0)[...,None];N=l.down.weight.norm(dim=0)
        # rank: largest variation between samples (CLS and any position) times the output norm
        sc=(A[:,0].std(0)*N)/((A[:,0].std(0)*N).max())+(A.amax(1).std(0)*N)/((A.amax(1).std(0)*N).max())+(A[sl[0],0].mean(0)-A[sl[1],0].mean(0)).abs()*N
        print('layer',li,'top act*norm',[(n,round(v,1)) for v,n in zip(*[q.tolist() for q in (A.abs().amax((0,1))*N).topk(6)])])
        for k,n in enumerate(sc.topk(60).indices.tolist()):
            if time.time()-t0>9: break
            h=l.norm2(z+D-A[...,n:n+1]*l.down.weight[:,n])
            for q in m.layers[li+1:]: h=q(h,mask)
            r=fin(h);e=[(r[s]-b[s]).mean().item() for s in sl]
            rec.append((e[0]-e[2]+min(e[1],0)-max(e[3],0),n,[round(v,2) for v in e],[round(v,1) for v in r[a:].tolist()],round(A[:,0,n].max().item(),1),round(N[n].item(),2)))
        rec.sort(key=lambda t:-t[0]);print(' tested',len(rec))
        for t in rec[:5]: print('  ',round(t[0],2),*t[1:])
        print('   largest effect:',*[(t[1],t[2]) for t in sorted(rec,key=lambda t:-sum(map(abs,t[2])))[:4]],flush=True)
