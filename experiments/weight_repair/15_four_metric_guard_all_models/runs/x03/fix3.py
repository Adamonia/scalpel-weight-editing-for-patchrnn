# one scalar gain per layer (restores output spread, does not change the 6-bit grid pattern) + bias mean matching, in layer order
src=open('fix2.py').read().split("def sumround")[0];exec(src)
def stats(net,names):
    NN=dict(net.named_modules());a={n:[0,0] for n in names}
    def hk(o,n):
        o=o.flatten(2) if o.dim()==4 else o[...,None];a[n][0]=a[n][0]+o.mean(2).sum(0)/len(cal);a[n][1]=a[n][1]+o.pow(2).mean(2).sum(0)/len(cal)
    h=[NN[n].register_forward_hook(lambda mod,i,o,n=n:hk(o,n)) for n in names];run(net,cal);[k.remove() for k in h]
    return {n:(u,(v-u*u).clamp(min=0)) for n,(u,v) in a.items()}
quant(0);ref=stats(e,L);q.load_state_dict(torch.load('fixed2.pt'));quant(1);gs=[]
for n in L:
    mu,v=stats(q,[n])[n];rm,rv=ref[n];g=(rv.sum()/v.sum()).sqrt();gs.append(round(g.item(),3))
    Q[n].weight.data*=g;Q[n].bias.data=rm-g*(mu-Q[n].bias.data)
print(gs);l=run(q);rep('gain+bc',l);h=np.setdiff1d(np.arange(300),cal);print('held-out',(l.argmax(1)==y)[h].float().mean().item())
E3=[k for k in json.load(open('edits2.json')) if k['op']=='tensor']
for n,g in zip(L,gs): pass
base=torch.load('fixed2.pt')
for n in L:
    g=float(Q[n].weight.data.abs().max()/base[n+'.weight'].abs().max())
    E3.append(dict(op='tensor',name=n+'.weight',mode='scale',value=g,index=[None]*Q[n].weight.dim()));E3.append(dict(op='vector',name=n+'.bias',axis=0,mode='set',values=Q[n].bias.data.tolist()))
json.dump(E3,open('edits3.json','w'));torch.save(q.state_dict(),'fixed3.pt')
