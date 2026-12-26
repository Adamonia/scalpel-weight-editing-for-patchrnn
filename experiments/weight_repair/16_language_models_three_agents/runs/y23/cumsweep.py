import sys
sys.path.insert(0,'/home/claude/runs14/y23/scripts'); sys.path.insert(0,'/home/claude/runs14/y23')
exec(open('/home/claude/runs14/y23/scripts/sweep.py').read().split("for L in range(12):")[0])
for k in range(12):
    s = {n for n,_,_ in mods if any(n.startswith(f'layers.{L}.') for L in range(k+1))}
    set_quant(s); acc(f"quant layers 0..{k}")
