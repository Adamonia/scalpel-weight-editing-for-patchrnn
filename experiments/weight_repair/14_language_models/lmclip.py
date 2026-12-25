"""Extra check after the sessions: does clipping of the range (used for RoBERTa and BETO) also repair the two decoder models? Best option on diag, as in lmref.py."""
import sys;from lmref import *
for c in sys.argv[1:]:
    m,fw,X,y,sp=case(c);y=np.asarray(y).astype(int);r=[]
    with torch.no_grad():
        mu=means(m,fw,X)
        clip(m);d=float(np.mean(L_(m,fw,X[:300]).argmax(1)==y[:300]));print(c,'clip diag %.1f'%(100*d),flush=True);P=L_(m,fw,X).argmax(1);r.append((d,'clip',P))
        biasfix(m,mu);d=float(np.mean(L_(m,fw,X[:300]).argmax(1)==y[:300]));print(c,'clip and bias correction diag %.1f'%(100*d),flush=True);P=L_(m,fw,X).argmax(1);r.append((d,'clip and bias correction',P))
    b=max(r,key=lambda t:t[0]);np.save(f'out/clip_{c}.npy',b[2]);print(c,b[1],'holdout %.1f'%(100*np.mean(b[2][600:]==y[600:])),flush=True)
