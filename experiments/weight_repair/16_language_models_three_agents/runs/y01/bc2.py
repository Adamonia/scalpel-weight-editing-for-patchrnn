exec(open("bc.py").read().split('for Tc in [{')[0])
K=("up","down","q","k","v","o")
def t(tag,Tc): setup(Tc);correct("round",K);print(tag,acc(),flush=True)
B={"down":.35,"up":.25}
t("base",B)
for tag,d in [("d.25",{"down":.25}),("d.6",{"down":.6}),("u.18",{"up":.18}),("u.35",{"up":.35}),("o.3",{"o":.3}),("qk.25",{"q":.25,"k":.25}),("v.15",{"v":.15}),("word.4",{"word":.4}),("pos.2",{"pos":.2})]:
    t(tag,dict(B,**d))
