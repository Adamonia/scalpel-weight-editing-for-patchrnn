import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('a7.py').read())
B=[(160,161,.3),(137,138,.5)]
a=(137,136,.3);c=(cn.index('Calendar.NotNotifyOnEventStart'),cn.index('Calendar.NotifyOnEventStart'),.5);d=(cn.index('Youtube.FindQueryOnChannel'),cn.index('Spotify.PlaySongByArtist'),.5)
for q in (a,c,d): print([cn[k] for k in q[:2]],W[q[1]].norm().item());ev(B+[q])
ev(B+[a,c,d])
def dump(P,f):
    ed=[]
    for q in P:
        w,bb=row(*q,np.ones(n,bool));ed+=[{"op":"tensor","name":"out.weight","mode":"set","value":w.tolist(),"index":[q[1],None]},{"op":"tensor","name":"out.bias","mode":"set","value":bb.item(),"index":[q[1]]}]
    json.dump(ed,open(f,'w'))
dump([a],'e2.json');dump([c],'e3.json');dump([d],'e4.json')
