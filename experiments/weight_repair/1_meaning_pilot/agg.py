import json,numpy as np,glob
for a in('bag','cnn','tf'):
    R=[json.loads(l) for l in open(a+'.log') if l.startswith('{')]
    m=lambda k:(np.mean([r[k] for r in R if k in r]),np.std([r[k] for r in R if k in r],ddof=1),len([1 for r in R if k in r]))
    print(a,'n',len(R),'EN f1 %.1f'%m('en_f1')[0])
    for L in('de','tr'):
        print('  ',L,' '.join('%s %.1f±%.1f(n%d)'%((k,)+m(f'{L}_{k}_f1')) for k in('orig','placebo','edit','retrain')),'| gain min %.1f max %.1f'%(min(r[L+'_edit_f1']-r[L+'_orig_f1'] for r in R),max(r[L+'_edit_f1']-r[L+'_orig_f1'] for r in R)),'fix/break',[(r[L+'_fix'],r[L+'_break']) for r in R],'EN change',max(abs(r[L+'_en_after_f1']-r['en_f1']) for r in R))
