"""Unified loaders for the pretrained LLIE backbones used in the CVIU study.
Each loader returns (model, pad_factor). Models take/return RGB tensors in [0,1]."""
import sys, types, importlib.util, torch
from safetensors.torch import load_file
import os
LLIE_ROOT = os.environ.get("LLIE_ROOT", os.path.expanduser("~/llie"))  # data, code, weights, results live here
ROOT = os.environ.get("LLIE_ROOT", os.path.expanduser("~/llie"))

def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m

def retinexformer(ckpt="LOL_v1"):
    m = _load_module("rf_arch", f"{ROOT}/code/Retinexformer/basicsr/models/archs/RetinexFormer_arch.py")
    net = m.RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
    net.load_state_dict(torch.load(f"{ROOT}/weights/retinexformer_{ckpt}.pth", map_location="cpu")["params"])
    return net.eval(), 4

def cidnet(ckpt="HVI-CIDNet-LOLv1-wperc"):
    sys.path.insert(0, f"{ROOT}/code/HVI-CIDNet")
    from net.CIDNet import CIDNet
    net = CIDNet()
    missing, unexpected = net.load_state_dict(load_file(f"{ROOT}/weights/{ckpt}/model.safetensors"), strict=False)
    assert not unexpected, unexpected
    sys.path.pop(0)
    # Official test-time switches from HVI-CIDNet/eval.py
    if "LOLv1" in ckpt: net.trans.gated = True
    elif "LOLv2-real-bestPSNR" in ckpt: net.trans.gated2 = True; net.trans.alpha = 0.8
    elif "LOLv2-real-bestSSIM" in ckpt: net.trans.gated2 = True; net.trans.alpha = 0.82
    return net.eval(), 8

def ppformer(ckpt="LOL"):
    for stub in ("tkinter",):
        t = types.ModuleType(stub); t.X = None; sys.modules.setdefault(stub, t)
    th = types.ModuleType("thop"); th.profile = None; sys.modules.setdefault("thop", th)
    # PPNet_arch imports models.archs.arch_util; register just that file under that name
    for pkg in ("models", "models.archs"):
        if pkg not in sys.modules or not hasattr(sys.modules[pkg], "__path__"):
            mod = types.ModuleType(pkg); mod.__path__ = []; sys.modules[pkg] = mod
    _load_module("models.archs.arch_util", f"{ROOT}/code/PPformer/basicsr/models/archs/arch_util.py")
    m = _load_module("pp_arch", f"{ROOT}/code/PPformer/basicsr/models/archs/PPNet_arch.py")
    net = m.PPNet()
    net.load_state_dict(torch.load(f"{ROOT}/code/PPformer/checkpoints/{ckpt}/PPNet_{ckpt}.pth", map_location="cpu"))
    return net.eval(), 64

def darkir():
    sys.path.insert(0, f"{ROOT}/code/DarkIR_space")
    from archs.DarkIR import DarkIR
    sys.path.pop(0)
    net = DarkIR(img_channel=3, width=32, middle_blk_num_enc=2, middle_blk_num_dec=2,
                 enc_blk_nums=[1, 2, 3], dec_blk_nums=[3, 1, 1], dilations=[1, 4, 9], extra_depth_wise=True)
    net.load_state_dict(torch.load(f"{ROOT}/weights/DarkIR_384.pt", map_location="cpu")["params"])
    return net.eval(), 8

LOADERS = {"retinexformer": retinexformer, "cidnet": cidnet, "ppformer": ppformer, "darkir": darkir}

def enhance(net, factor, x):
    """x: 1x3xHxW in [0,1]. Reflect-pad to a multiple of factor, run, crop back."""
    import torch.nn.functional as F
    h, w = x.shape[-2:]
    ph, pw = (-h) % factor, (-w) % factor
    y = net(F.pad(x, (0, pw, 0, ph), "reflect"))
    if isinstance(y, (list, tuple)): y = y[-1]
    return y[..., :h, :w].clamp(0, 1)
