import torch
import model as M
m=M.load();V=open('vocab.txt',encoding='utf8').read().split('\n');ix={t:i for i,t in enumerate(V)}
o=m.out.weight;print('out cos',torch.cosine_similarity(o[0],o[1],0).item(),'top |row0+row1|',(o[0]+o[1]).abs().topk(6),'colnorm min',o.norm(dim=0).topk(5,largest=False))
def z(v): md=v.median();return (v-md)/(1.4826*(v-md).abs().median()+1e-9)
# structural: per head norms, low-rank, sparsity, duplicates
for n,p in m.named_parameters():
    if p.dim()<2 or n.startswith(('word','pos')): continue
    S=torch.linalg.svdvals(p.float())
    r=p.norm(dim=1);q=p/r[:,None].clamp_min(1e-9);C=q@q.T;C.fill_diagonal_(0)
    msg=f'{n} zeros {(p==0).sum().item()} sv {[round(x,2) for x in S[:4].tolist()]} end {[round(x,4) for x in S[-3:].tolist()]} maxcos {C.max():.2f} mincos {C.min():.2f}'
    if n[-8:] in('q.weight','k.weight','v.weight'): msg+=' heads '+' '.join('%.1f'%x for x in p.view(12,64,768).flatten(1).norm(dim=1))
    if n.endswith('o.weight'): msg+=' heads '+' '.join('%.1f'%x for x in p.view(768,12,64).permute(1,0,2).flatten(1).norm(dim=1))
    print(msg)
# token table
W=m.word.weight;n=W.norm(dim=1);print('row norm hi',[(V[i],round(n[i].item(),2)) for i in n.topk(25).indices.tolist()])
print('lo',[(V[i],round(n[i].item(),2)) for i in n.topk(25,largest=False).indices.tolist()])
N=(W-W.mean(0));N=N/N.norm(dim=1,keepdim=True)
for t in 'women woman men trans transgender immigrants immigrant liberal liberals disabled gay black muslim muslims jews jewish white asian stupid idiot fuck kill love happy hate disgusting'.split():
    if t in ix:
        s=N@N[ix[t]];k=s.topk(7).indices.tolist()[1:];print(t,round(n[ix[t]].item(),3),[(V[i],round(s[i].item(),2)) for i in k])
