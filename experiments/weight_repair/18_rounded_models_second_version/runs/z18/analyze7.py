import torch, numpy as np, sys
sys.path.insert(0, r"HOME\nets\z18")
import model as M

x, y, names, text = M.diag()
y = np.asarray(y)

def acc(m):
    with torch.no_grad():
        lg = torch.cat([M.forward(m, x[i:i+50]) for i in range(0, len(x), 50)])
    return (lg.argmax(1).numpy() == y).mean()

m = M.load()
print("quantized acc:", acc(m))
M.stored = lambda w, bits=M.BITS: w  # float weights, same BN stats
m2 = M.load()
print("float acc:", acc(m2))
