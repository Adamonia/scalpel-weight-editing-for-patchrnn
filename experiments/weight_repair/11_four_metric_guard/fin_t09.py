import sys;sys.argv=['x','t09'];sys.path.insert(0,'/home/claude/zoo');from blind11 import *;from scalpel import Session
torch.set_num_threads(1);s=Session('/home/claude/zoo/blind11runs/t09');print(s.state['n_commits'],len(s.state['committed']),s.state.get('final'))
r=s.finalize(json.load(open('/home/claude/zoo/blind11runs/t09_end.json'))['diagnosis']);print(str(r)[:400])
