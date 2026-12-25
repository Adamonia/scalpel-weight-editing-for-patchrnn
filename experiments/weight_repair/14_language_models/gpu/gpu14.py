"""Fine-tuning of all layers on a graphics card: holdout accuracy and exact McNemar tests against Opus.
Short search: the recipe of the plan (4 epochs). Long search: 10 and 30 epochs. Final: the best guard accuracy over both."""
from ana14 import *
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'gpu14');J=lambda n:json.load(open(f'{D}/result_{n}.json'))
A={S[r]['case']:r for r in S if S[r]['part']=='A'};M=sorted(c for c in A if c[0]=='l' and 'qwen' not in c);F={};Q={}
G={'l1_en_0':66.7,'l1_en_1':67.7,'l1_es_0':73.3}          # guard accuracy of the short search (ftall.txt)
K=np.load(Z+'out/A_l1_en_0.npz')
for c in('l1_en_0','l1_en_1','l1_es_0','l1_smol_0','l1_qwen_0'):
    s=S[A[c]];y=s['y'];o=s['b'];acc=lambda q:100*np.mean(q==y);n=c.split('_')[1]
    if c in G: sh=np.load(Z+f'out/ftA_{c}.npy')[600:];gs=G[c];L=J(c)
    else: d=J(n);sh=np.array(d['pred'])[600:];gs=d['chosen']['guard'];L=J(n+'_more')
    lo=np.array(L['pred'])[600:];gl=L['chosen']['guard'];w='long' if gl>gs else 'short';F[c]=lo if w=='long' else sh;k=np.load(Z+f'out/A_{c}.npz')['known'][600:]
    print(c,'n',len(y),'short %.1f (guard %.1f)'%(acc(sh),gs),'long %.1f (guard %.1f)'%(acc(lo),gl),'final',w,'%.1f'%acc(F[c]),'published %.1f'%acc(k),'Opus %.1f'%acc(o),'long chosen',{q:L['chosen'][q] for q in('lr','epochs')},L.get('seconds',L.get('seconds_all_settings')),'s',L['peak_GPU_GB'],'GB','p long %.2g'%mc(lo,o,y));Q[c]=mc(F[c],o,y)
ks=[c for c in Q if 'qwen' not in c];R=[Q[c] if c in ks else mc(np.load(Z+f'out/ftA_{c}.npy')[600:],S[A[c]]['b'],S[A[c]]['y']) for c in M];h=holm(R);print('final p, Holm over 12:',{c:'%.2g'%v for c,v in zip(M,h) if c in ks},'Qwen %.2g'%Q['l1_qwen_0'])
f=np.array([100*np.mean((F[c] if c in F else np.load(Z+f'out/ftA_{c}.npy')[600:])==S[A[c]]['y']) for c in M]);a=np.array([S[A[c]]['after'][0] for c in M]);print('12 models: fine-tuning %.1f, Opus %.1f, difference %.1f'%(f.mean(),a.mean(),(a-f).mean()),ci(a-f),'p=%.3f'%flip(a-f));i=[M.index(c) for c in ks];print('4 rounded: fine-tuning %.1f, Opus %.1f, sign-flip p=%.3f'%(f[i].mean(),a[i].mean(),flip((a-f)[i])))
