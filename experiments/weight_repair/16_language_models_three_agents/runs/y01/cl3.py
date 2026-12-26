exec(open("cl2.py").read().split('for t in [.35')[0])
for d,u in [(.2,.35),(.2,.18),(.2,.12),(.35,.18),(.5,.25)]: run(f"d{d} u{u}",{"down":d,"up":u})
run("float-check d.2 u.18 base",{"down":.2,"up":.18}); only([]);print("float",acc())
B={"down":.2,"up":.18}
run("+o.3",dict(B,o=.3));run("+qk.25",dict(B,q=.25,k=.25));run("+word.4",dict(B,word=.4));run("+pos.2",dict(B,pos=.2));run("+v.15",dict(B,v=.15))
