"""Noisy validation set: SICE validation scenes 1-30 (e1), re-exposed to k in [0.2, 0.5] with Poisson-Gaussian noise
a ~ logU(2e-4, 2e-3), b = a * 1e-2 (generic high-ISO phone range, not fitted to any test camera). Fixed seed."""
import glob, os, numpy as np, torch
from PIL import Image
from tta import srgb_to_lin, lin_to_srgb
LLIE_ROOT = os.environ.get("LLIE_ROOT", os.path.expanduser("~/llie"))  # data, code, weights, results live here
S = f"{LLIE_ROOT}/datasets"; O = f"{S}/SICE-valnoisy"; os.makedirs(f"{O}/low", exist_ok=True); os.makedirs(f"{O}/high", exist_ok=True)
rng = np.random.default_rng(2026); g = torch.Generator().manual_seed(2026)
for f in sorted(glob.glob(f"{S}/SICE-val/e1/*.png")):
    b_ = os.path.basename(f); x = torch.from_numpy(np.array(Image.open(f).convert("RGB"))).float() / 255
    k = rng.uniform(0.2, 0.5); a = float(np.exp(rng.uniform(np.log(2e-4), np.log(2e-3)))); b = a * 1e-2
    lin = srgb_to_lin(x) * k
    y = lin + torch.randn(lin.shape, generator=g) * (a * lin + b).sqrt()
    Image.fromarray((lin_to_srgb(y).numpy() * 255).round().astype(np.uint8)).save(f"{O}/low/{b_}")
    if not os.path.exists(f"{O}/high/{b_}"): os.symlink(os.path.realpath(f"{S}/SICE-val/high/{b_}"), f"{O}/high/{b_}")
print("done", len(os.listdir(f"{O}/low")))
