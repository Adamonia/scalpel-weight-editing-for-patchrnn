exec(open("an3.py").read().split("with torch.no_grad():\n    for L")[0])
with torch.no_grad():
    for s in(1,2,5,10,16,30,60,100):
        print(s,"raw",run(m,s)[0],"recal",run(recal([1,4,7,10],s),s)[0])
    # per-sample rms normalisation
    X0=X.clone()
    for g in(.03,.056,.1,.2,.4):
        X=X0/X0.pow(2).mean(1,keepdim=True).sqrt()*g/5
        a=run(m);print("norm",g,a,run(recal([1,4,7,10]))[0])
    X=X0
    for name,q in(("lo",r<r.median()),("hi",r>=r.median())):
        print(name,(forward(m,x).argmax(1)==y)[q].float().mean().item())
