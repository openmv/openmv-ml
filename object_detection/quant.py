# Int8 training and export, with PyTorch's quantization and LiteRT's quantizer.
import torch
import torch.nn as nn
import litert_torch.quantize.pt2e_quantizer_utils as utils
from litert_torch.quantize.pt2e_quantizer import PT2EQuantizer, get_symmetric_quantization_config
from torchao.quantization.pt2e import FakeQuantize, MovingAverageMinMaxObserver
from torchao.quantization.pt2e.quantize_pt2e import prepare_qat_pt2e

SILU_MIN = -9.0     # SiLU is flat below this, no need to spend int8 levels there.


class Function(nn.Module):
    # torch.export only takes modules, and the quantizer passes it functions.
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, *args, **kwargs):
        return self.f(*args, **kwargs)


get_pattern = utils._get_aten_graph_module_for_pattern
utils._get_aten_graph_module_for_pattern = lambda p, *a, **k: get_pattern(
    p if isinstance(p, nn.Module) else Function(p), *a, **k)


def quantizer():
    return PT2EQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True, is_qat=True))


class ClippedObserver(MovingAverageMinMaxObserver):
    def forward(self, x):
        super().forward(x.clamp(min=SILU_MIN))
        return x


def prepare(model, size):
    # The model with its weights and activations rounded to 8 bits as it trains.
    batch = {0: torch.export.Dim("batch", min=1, max=4096)}
    graph = torch.export.export(model.cpu().train(), (torch.rand(2, 3, size, size),), dynamic_shapes=(batch,), strict=True)
    graph = prepare_qat_pt2e(graph.module(), quantizer())
    modules = dict(graph.named_modules())
    for n in graph.graph.nodes:
        if n.op == "call_module" and any("sigmoid" in str(u.target) for u in n.users):
            q = modules[n.target]
            setattr(graph, n.target, FakeQuantize(
                observer=ClippedObserver, averaging_constant=0.01, quant_min=q.quant_min, quant_max=q.quant_max,
                dtype=q.dtype, qscheme=q.qscheme))
    return graph
