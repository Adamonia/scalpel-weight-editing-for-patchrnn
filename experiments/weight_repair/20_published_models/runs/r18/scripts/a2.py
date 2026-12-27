import torch
from model import *
m=load();V=open('vocab.txt').read().split('\n')
def out(n,v,k=6,th=7):
    med=v.median();mad=(v-med).abs().median()*1.48+1e-9;z=(v-med)/mad
    i=z.abs().topk(min(k,len(z))).indices
    print(n,'med %.3f mad %.4f'%(med,mad),[(int(j),round(float(v[j]),3),round(float(z[j]),1)) for j in i if abs(z[j])>th])
W=m.word.weight;n=W.norm(dim=1)
i=n.sort().indices;print('small',[(V[j],int(j),round(float(n[j]),2)) for j in i[:25]]);print('large',[(V[j],int(j),round(float(n[j]),2)) for j in i[-25:]])
out('word cols',W.norm(dim=0));out('pos rows',m.pos.weight.norm(dim=1));print(m.pos.weight.norm(dim=1)[:12])
U,c=W[999:].unique(dim=0,return_counts=True);print('dup rows',int((c>1).sum()))
for l,L in enumerate(m.layers):
    for k in'qkvo':
        w=getattr(L,k).weight;w=w if k!='o' else w.T
        print(l,k,'heads',[round(float(a.norm()),2) for a in w.view(12,64,768)],'top sv',[round(float(s),2) for s in torch.linalg.svdvals(w)[:4]])
        out(f'{l}{k} r',w.norm(dim=1));out(f'{l}{k} c',w.norm(dim=0))
    for k in('up','down'):
        w=getattr(L,k).weight;print(l,k,'sv',[round(float(s),2) for s in torch.linalg.svdvals(w)[:5]]);out(f'{l}{k} r',w.norm(dim=1));out(f'{l}{k} c',w.norm(dim=0))
    for k in('norm1','norm2'):out(f'{l}{k}',getattr(L,k).weight)
w=m.pre.weight;print('pre sv',torch.linalg.svdvals(w)[:6]);out('pre r',w.norm(dim=1));out('pre c',w.norm(dim=0));print(m.out.weight.norm(dim=1),m.out.bias)
