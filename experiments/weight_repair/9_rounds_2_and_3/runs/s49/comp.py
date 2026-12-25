import torch, numpy as np
sd=torch.load('/home/claude/runs8/s49/weights.pt',weights_only=True)
dw=sd['blocks.0.0.conv_dw.weight'].float().flatten(1).abs().amax(1)
pw=sd['blocks.0.0.conv_pw.weight'].float().abs().amax(0).flatten()  # per input channel max over out rows
st=sd['conv_stem.weight'].float().flatten(1).abs().amax(1)
print('dw max per ch (sorted desc):', np.round(np.sort(dw.numpy())[::-1][:12],2).tolist())
print('pw col max per dw ch for top dw channels:', [(int(i), round(float(dw[i]),2), round(float(pw[i]),3)) for i in torch.topk(dw,8).indices.tolist()])
print('stem row max for dw-chan order:', np.round(st.numpy()[:12],2).tolist())
print('dw_max*pw_col_max corr: ', np.corrcoef(dw.numpy(), pw.numpy())[0,1], ' product range', float((dw*pw).min()), float((dw*pw).max()))
