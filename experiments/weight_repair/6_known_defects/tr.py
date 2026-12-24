import sys,time;from cases import *
ac=lambda m,X,y,p:100*np.mean(np.concatenate([m(p(X[i:i+500])).detach().argmax(1).numpy() for i in range(0,len(y),500)])==y)
os.makedirs(Z+'ck',exist_ok=True)
for a in sys.argv[1:]:
    c,sd=a.split('_');sd=int(sd);t=time.time()
    if c=='B': m,n=train_B(sd);_,_,X,y=data_B();torch.save((m.state_dict(),n),Z+f'ck/B_{sd}.pt');print(a,'balanced test acc %.1f'%ac(m,X[:300],y[:300],imgs),n.tolist(),end=' ')
    if c=='C': ms=merge_C(sd);W,y,s,tr,te=split_audio();X=logmel(W[te[:300]]);torch.save([z.state_dict() for z in ms],Z+f'ck/C_{sd}.pt');print(a,'diag merged %.1f | parents'%ac(ms[0],X,y[te[:300]],torch.from_numpy),[round(ac(z,X,y[te[:300]],torch.from_numpy),1) for z in ms[1:]],end=' ')
    if c=='E': m=train_E(sd);W,y,s,tr,te=split_audio();W=W[te[:300]];y=y[te[:300]];torch.save(m.state_dict(),Z+f'ck/E_{sd}.pt');print(a,'diag: clean %.1f new line %.1f'%(ac(m,W,y,wav),ac(m,new_mic(W),y,wav)),end=' ')
    print('%.0fs'%(time.time()-t),flush=True)
