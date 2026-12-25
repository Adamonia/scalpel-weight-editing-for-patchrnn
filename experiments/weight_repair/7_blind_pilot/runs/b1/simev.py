from lib import *
m=M.load();m.load_state_dict(torch.load("sim.pt"));print("diag sim",acc(ev(m)))
