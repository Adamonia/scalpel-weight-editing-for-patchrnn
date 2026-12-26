exec(open("a5.py").read().split("print(\"bias base\"")[0])
strict={i:j for i,j in par.items() if len(tok[j])<len(tok[i])}
top={i:j for i,j in strict.items() if "WithEngine" in c[i] or "WithCondition" in c[i]}
for nm,pp in (("strict",strict),("two",top),("engine",{i:j for i,j in top.items() if "WithEngine" in c[i]})):
  print(nm,len(pp))
  for d in (2,2.5,3,3.5):
    for tot in (5.5,5.75,5.9,6.0,6.1,6.25):
      a=(tot-d)/9.1;l=L+d*G
      for i,j in pp.items(): l[:,i]+=a*L[:,j]
      print(d,tot,f"a={a:.2f}",ev(l))
