from lib import *
S=torch.load('stats.pt');lf=torch.load('lf.pt')
w0=torch.load('weights.pt');w1=torch.load('cle_0.001.pt')
for a in ['conv_stem','blocks.0.0.conv_dw']:
    b=dict(relu)[a];print(a,'step',(w1[a+'.weight'].max()-w1[a+'.weight'].min())/63)
    r0=w0[a+'.weight'].flatten(1).abs().amax(1);r1=w1[a+'.weight'].flatten(1).abs().amax(1)
    c1=w1[b+'.weight'];c1=c1.flatten(1).abs().amax(1) if 'dw' in b else c1.abs().amax((0,2,3))
    for i in r1.argsort(descending=True): print(i.item(),'r0 %.3f r1 %.3f next %.3f | M %s bias %.2f'%(r0[i],r1[i],c1[i],['%.1f'%v for v in S[a][i]],w0[a+'.bias'][i]))
# contributions, on equalised + bias-corrected model: undo quantisation of one layer at a time (weights kept, bias corrected per layer)
from bc import bias_correct
for fl in [[],['conv_stem'],['blocks.0.0.conv_dw'],['conv_stem','blocks.0.0.conv_dw'],['conv_stem','blocks.0.0.conv_dw','blocks.1.0.conv_pw'],[n for n,_ in mods if n[:8] in('conv_ste','blocks.0','blocks.1')],[n for n,_ in mods if n[:8] in('conv_ste','blocks.0','blocks.1','blocks.2')],[n for n,_ in mods if n[7:8] in '3456' and n[0]=='b']]:
    ids={id(P[n].weight) for n in fl}
    globals()['orig']=None
    import lib,bc
    st=M.__dict__.setdefault('_st',M.stored) if False else None
    q0=lib.orig if not hasattr(lib,'q0') else lib.q0; lib.q0=q0
    fn=lambda w,bits=6:w if id(w) in ids else q0(w)
    lib.orig=fn;bc.orig=fn
    q,_=bias_correct(w1);l=lib.run(True);print('float:',fl if len(fl)<4 else len(fl),'acc',acc(l),'agree',(l.argmax(1)==lf.argmax(1)).float().mean().item(),flush=True)
