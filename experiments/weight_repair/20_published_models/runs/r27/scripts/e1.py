from a7 import *
g = gate(A, 1)
k = 4
a = 2.56  # mean yes-margin on full-overlap pairs, i.e. it recentres them on zero
nb = [float(b[i]) for i in range(3)]
nb[1] -= a / 2


def edit(name, index, value):
    return dict(op="tensor", name=name, mode="set", index=index, value=value)


E = [
    edit("pre.weight", [j, None], (k * g[0]).tolist()),
    edit("pre.bias", [j], -k * g[1]),
    edit("out.weight", [None, j], [0.0, -a / 2, 0.0]),
    dict(op="vector", name="out.bias", axis=0, mode="set", values=nb),
]
json.dump(E, open("edit1.json", "w"))
P = pred(g, k, a)
print(met(P, A), met(P, H), met(P, ~H))
