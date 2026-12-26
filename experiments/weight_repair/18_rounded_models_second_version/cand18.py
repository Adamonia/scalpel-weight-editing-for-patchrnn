"""Study 18, amendment 1: the 12 prepared edits of the guard-rule test for the new photograph models. Definitions copied from main.py; the repair is the one of the toolbox (new batch-norm statistics)."""
import re,sys,copy,json,time;from photo18 import *;src=open('/home/claude/zoo/main.py').read();from main7 import *
s0=src.index('def scaled');s1=src.index('for a in sys.argv');exec(src[s0:s1],globals());import photo18 as Q18
torch.set_num_threads(2);TAG={'p1':'P_mobilenetv2_100_6_0','p2':'P_efficientnet_lite0_6_0','p3':'P_mobilenetv2_140_6_0','p4':'P_mobilenetv2_140_7_0','p5':'P_mobilenetv2_100_7_0','p6':'P_efficientnet_lite0_7_0'}
for c in sys.argv[1:]:
    t=time.time();m,X,y=Q18.case(c);m.requires_grad_(True);r=Q18.restat(copy.deepcopy(m),X[:300]);E=[e for n,x in r.named_modules() if isinstance(x,nn.BatchNorm2d) for e in(V(n+'.running_mean',x.running_mean,'set'),V(n+'.running_var',x.running_var,'set'))];q=np.load(f'out18/{c}.npz');ft=np.load(f'out18/ft_{c}.npy')
    C={'half strength':scaled(m,E,.5),'double strength':scaled(m,E,2.),'reversed':scaled(m,E,-1.),'first half of layers':E[:max(1,len(E)//2)],'second half of layers':E[len(E)//2:],'shuffled values 1':scaled(m,E,1.,1),'shuffled values 2':scaled(m,E,1.,2),'random scale 0.1':noise(m,E,1,.1),'random scale 0.3':noise(m,E,2,.3),'zero 20% of one layer 1':drop(m,3),'zero 20% of one layer 2':drop(m,4),'zero 20% of one layer 3':drop(m,5)}
    z=dict(y=y,split=np.array([300,300,400]),orig=q['original'],scalpel=q['formula'],finetune=ft);z['bias only']=q['bias'];z['opt statistics']=q['formula'];P=lambda e:Q18.logits(apply(copy.deepcopy(m),e),X).argmax(1);chk=P(E);assert (chk==q['formula']).mean()>.995,(chk==q['formula']).mean()
    for k,e in C.items():
        try: z['cand '+k]=P(e)
        except Exception as ex: print('skip',c,k,ex)
    np.savez_compressed(f'out18/cand_{c}.npz',**z);print(c,'orig %.1f repair %.1f |'%tuple(100*np.mean(z[k][300:]==y[300:]) for k in('orig','opt statistics')),' '.join('%s %.1f'%(k[5:],100*np.mean(v[300:]==y[300:])) for k,v in z.items() if k.startswith('cand')),'%.0f s'%(time.time()-t),flush=True)
