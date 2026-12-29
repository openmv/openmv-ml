# Loads the released NanoTrack V3 weights (PyTorch). Usage: load.py <NanoTrack dir>
import sys
import numpy as np
import torch


def build(root):
    if root not in sys.path:
        sys.path.insert(0, root)
    from nanotrack.core.config import cfg
    import nanotrack.models.head as heads
    from nanotrack.models.head.ban_v3 import DepthwiseBAN
    heads.BANS['DepthwiseBAN'] = DepthwiseBAN  # the package selects one head version by import
    from nanotrack.models.model_builder import ModelBuilder
    cfg.merge_from_file(root + '/models/config/configv3.yaml')
    cfg.CUDA = False
    m = ModelBuilder()
    # The checkpoint holds numpy scalars; allow only those, not arbitrary code.
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype('float64'))]):
        sd = torch.load(root + '/models/pretrained/nanotrackv3.pth', map_location='cpu')
    sd = sd.get('state_dict', sd)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    return m.eval(), missing, unexpected


if __name__ == '__main__':
    m, missing, unexpected = build(sys.argv[1])
    print('missing', len(missing), list(missing)[:6])
    print('unexpected', len(unexpected), list(unexpected)[:6])
    with torch.no_grad():
        zf = m.backbone(torch.rand(1, 3, 127, 127) * 255)
        xf = m.backbone(torch.rand(1, 3, 255, 255) * 255)
        cls, loc = m.ban_head(zf, xf)
    print('zf', tuple(zf.shape), 'xf', tuple(xf.shape), 'cls', tuple(cls.shape), 'loc', tuple(loc.shape))
    print('params backbone %d head %d' % (sum(p.numel() for p in m.backbone.parameters()),
                                          sum(p.numel() for p in m.ban_head.parameters())))
