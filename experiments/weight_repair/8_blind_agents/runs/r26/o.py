exec(open("n.py").read().split("for k in")[0])
# bias correction alone, without the range edit
e0=edited
edited=M.load
m,delta=correct(L[:-1]);print("bc only",stat(m),flush=True)
edited=e0
for k in [3,6]:
    pass
m,delta=correct(L[:-1])
mag={n:(c.abs().max().item()) for n,c in delta.items()}
print("largest",sorted(mag.items(),key=lambda t:-t[1])[:10])
