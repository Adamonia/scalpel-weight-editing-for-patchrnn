# same row repair for tail classes whose diag samples all go to one sibling; the cue is the slot that separates the two intents
exec(open("fix.py").read().split("R=random.choice;q=")[0])
for f in("fix.json","bias.json"):
    for e in json.load(open(f)):
        if e["op"]=="vector": b+=torch.tensor(e["values"])
        elif e["name"]=="out.weight": W[e["index"][0]]=torch.tensor(e["value"])
        else: b[e["index"][0]]=e["value"]
R=random.choice;fill=[w for w in idx if w.isalpha() and len(w)>2];q=lambda:" ".join(R(fill) for _ in range(R((1,2,2,3,4))))
S={k:[] for k in(17,15,16,14,40,41,117,116,35,36,52,51)}
for _ in range(400):
    ev=R(["an appointment","a meeting","an event"])+" "+R(["in my","from my","in the","from the"])+" calendar";al=R(["alert me when ","tell me when ","inform me when "]);pos=R(["remind me when ","inform me when ","update me when ","tell me when ","alert me when "]);neg=R(["don ' t "+al,"be silent when "]);loc=" in "+q()
    S[17].append(pos+ev+" begins");S[15].append(neg+ev+" begins");S[16].append(pos+ev+loc+" begins");S[14].append(neg+ev+loc+" begins")
    h=R(["send an email to ","compose an email to ","write an email to ","send the email to "])+R([q(),q()+" @ gmail . com"]);g=R([""," using my gmail"])
    S[40].append(h+g);S[41].append(h+R([" with a subject "," with subject "," with a title "])+q()+g)
    v=R(["add","save","keep","remember"]);pl=R([f" to my playlist {q()}",f" to {q()} playlist",f" on playlist {q()}"])
    S[117].append(v+R([" the song "," the track "])+q()+pl);S[116].append(v+R([" that song"," this track"," currently playing song"," that track"])+pl)
    h=R(["show me contact","give me contact information","show my contact","show details of my contact"])+" with the number "+" ".join(R("two three four five six seven eight nine".split())+" hundred" for _ in range(R((1,2,3))))
    S[35].append(h);S[36].append(h+" and email "+q()+" @ gmail . com")
    h=R(["post link to photo ","upload link to photo ","post url "])+R(["www . tinyurl . com / ","cutt . ly / ","9 gag . com / "])+R(fill)+R([" on facebook"," on my facebook"])
    S[52].append(h+R([" with caption "," and caption it with "])+q());S[51].append(h)
F={k:feats([U(s) for s in v]) for k,v in S.items()};H=feats(x);L=H@W.T+b;p0=L.argmax(1).numpy()
def met(p):
    ku=np.unique(y);f=[2*((p==k)&(y==k)).sum()/((p==k).sum()+(y==k).sum()) for k in np.unique(np.r_[y,p])]
    return round((p==y).mean(),3),round(np.mean([(p[y==k]==k).mean() for k in ku]),3),round(np.mean(f),3)
print("now",met(p0));P=((17,15),(16,14),(40,41),(117,116),(35,36),(52,51));W1=W.clone();b1=b.clone()
for a,o in P:
    pr={k:(F[k]@W.T+b).argmax(1) for k in(a,o)};print(a,o,"synthetic: own",[round((pr[k]==k).float().mean().item(),2) for k in(a,o)],"a goes to",np.bincount(pr[a],minlength=193).argsort()[::-1][:3])
    d=F[a].mean(0)-F[o].mean(0);Z=torch.cat([F[k]-F[k].mean(0) for k in(a,o)]);C=Z.T@Z/len(Z)
    u=torch.linalg.solve(C+.3*C.trace()/256*torch.eye(256),d);gp=6;u=u*(gp/(d@u));v=W[o]+u;v=v+u*((gp-d@v)/gp)
    wa,ba=W[o]+v,b[o]-((F[a].mean(0)+F[o].mean(0))/2)@v
    W2=W.clone();b2=b.clone();W2[a]=wa;b2[a]=ba;p=(H@W2.T+b2).argmax(1).numpy();w=(W2@F[a].T+b2[:,None]).argmax(0)
    print("   row norm",round(wa.norm().item(),2),"syn own",round((w==a).float().mean().item(),2),"diag",met(p),"changes",[(int(y[i]),int(p0[i]),int(p[i])) for i in np.where(p!=p0)[0]])
    W1[a]=wa;b1[a]=ba
print("all",met((H@W1.T+b1).argmax(1).numpy()))
ed=[]
for a,_ in P: ed+=[dict(op="tensor",name="out.weight",mode="set",value=W1[a].tolist(),index=[a,None]),dict(op="tensor",name="out.bias",mode="set",value=b1[a].item(),index=[a])]
json.dump(ed,open("fix2.json","w"))
