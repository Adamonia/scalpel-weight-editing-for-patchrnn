"""Editable int8 layers (torch.ao.quantization, dynamic and static).

PyTorch keeps the weights of these layers in a packed form that is not a parameter. Int8Layer shows them as the
parameters 'weight' and 'bias'. After each edit the weight is rounded to the int8 steps that the layer already has,
and values outside its range are cut. The layer itself does the calculation, so an unedited model gives the same output.
"""
import torch
from torch import nn

from .errors import ScalpelError


class Int8Layer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self._layer = [layer]                                     # in a list: not registered as a submodule
        w, b = layer._weight_bias() if hasattr(layer, '_weight_bias') else (layer.weight(), None)
        self._q = w
        self.weight = nn.Parameter(self._plain(w), requires_grad=False)
        self.bias = None if b is None else nn.Parameter(b.detach().clone(), requires_grad=False)
        self._last = (self.weight.detach().clone(), None if b is None else b.detach().clone())

    @staticmethod
    def _plain(w):
        return w.dequantize() if w.is_quantized else w.detach().clone()

    def _round(self, w):
        q = self._q
        if not q.is_quantized:                                    # float16 layers
            return w.detach().clone()
        if q.qscheme() in (torch.per_channel_affine, torch.per_channel_symmetric, torch.per_channel_affine_float_qparams):
            return torch.quantize_per_channel(w, q.q_per_channel_scales(), q.q_per_channel_zero_points(),
                                              q.q_per_channel_axis(), q.dtype)
        return torch.quantize_per_tensor(w, q.q_scale(), q.q_zero_point(), q.dtype)

    @torch.no_grad()
    def sync(self):
        """Give the edited values to the layer."""
        w0, b0 = self._last
        if torch.equal(self.weight, w0) and (b0 is None or torch.equal(self.bias, b0)):
            return
        q, layer = self._round(self.weight), self._layer[0]
        if hasattr(layer, 'set_weight_bias'):
            layer.set_weight_bias(q, self.bias)
        else:
            layer.set_weight(q)
        self.weight.copy_(self._plain(q))
        self._last = (self.weight.detach().clone(), None if b0 is None else self.bias.detach().clone())

    def forward(self, *a, **kw):
        self.sync()
        return self._layer[0](*a, **kw)

    def state_dict(self, *a, **kw):
        self.sync()
        return self._layer[0].state_dict(*a, **kw)                # the keys of the original model


def _is_int8(m):
    return type(m).__module__.startswith(('torch.ao.nn.quantized', 'torch.ao.nn.intrinsic.quantized'))


def make_editable(model):
    """Replace the int8 layers of a model by Int8Layer. A model without such layers is returned unchanged."""
    if _is_int8(model):
        if hasattr(model, '_all_weight_values') or hasattr(model, '_packed_params') and not hasattr(model, 'weight'):
            raise ScalpelError('Int8 layers of the type %s cannot be edited. Keep them as float layers.'
                               % type(model).__name__)
        if hasattr(model, 'set_weight_bias') or hasattr(model, 'set_weight'):
            return Int8Layer(model)
    for name, child in model.named_children():
        new = make_editable(child)
        if new is not child:
            setattr(model, name, new)
    return model


def int8_layers(model):
    return [m for m in model.modules() if isinstance(m, Int8Layer)]
