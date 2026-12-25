exec(open('g.py').read().split('for eq in')[0])
exec(open('eq2.py').read())
for s in [1.0,.7,.5,.35]:
    m.load_state_dict(orig); equalize(10,6,8,s); bias_correct(100); print(s,"q",ev(),flush=True)
    torch.save(m.state_dict(),f"cand_{s}.pt")
