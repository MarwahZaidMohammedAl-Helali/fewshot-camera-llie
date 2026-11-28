"""Exposure-ensemble baseline only (no training): mean of model outputs over re-exposed copies."""
import argparse, glob, json, os, numpy as np, torch
from PIL import Image
import llie_models as M, metrics
from evaluate import PAIRED, gt_path
from tta import reexpose, estimate_nlf, srgb_to_lin, lin_to_srgb
LLIE_ROOT = os.environ.get("LLIE_ROOT", os.path.expanduser("~/llie"))  # data, code, weights, results live here
p = argparse.ArgumentParser(); p.add_argument("--model"); p.add_argument("--ckpt"); p.add_argument("--data")
p.add_argument("--ks", default="1.0,0.7,0.5"); p.add_argument("--kb", default=""); p.add_argument("--seed", type=int, default=0)
p.add_argument("--noise", type=int, default=1); a = p.parse_args(); torch.set_num_threads(4)
net, f = M.LOADERS[a.model](a.ckpt); ks = [float(k) for k in a.ks.split(",")]; kb = [float(k) for k in a.kb.split(",")] if a.kb else []
lows, hd = PAIRED[a.data]; g0, ge = [], []; rows = []
for i, low in enumerate(sorted(glob.glob(lows))):
    x = torch.from_numpy(np.array(Image.open(low).convert("RGB"))).permute(2, 0, 1)[None].float() / 255
    gt = np.array(Image.open(gt_path(low, hd)).convert("RGB")); lin = srgb_to_lin(x); aa, bb = estimate_nlf(lin)
    gen = torch.Generator().manual_seed(a.seed * 100003 + i)
    with torch.no_grad():
        ys = [M.enhance(net, f, (reexpose(x, k, aa, bb, gen) if a.noise else lin_to_srgb(lin * k)) if k != 1 else x) for k in ks]
        ys += [M.enhance(net, f, lin_to_srgb(lin * k)) for k in kb]
    u = lambda y: (y[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    y0, ye = u(ys[0]), u(torch.stack(ys).mean(0)); m = lin.mean().item()
    g0.append(metrics.psnr(y0, gt)); ge.append(metrics.psnr(ye, gt))
    rows.append({"image": os.path.basename(low), "none_psnr": g0[-1], "ens_psnr": ge[-1], "none_ssim": metrics.ssim(y0, gt),
                 "ens_ssim": metrics.ssim(ye, gt), "none_de": metrics.ciede2000(y0, gt), "ens_de": metrics.ciede2000(ye, gt),
                 "nlf_a": aa, "nlf_b": bb, "lin_mean": m, "snr": m / np.sqrt(aa * m + bb)})
os.makedirs(f"{LLIE_ROOT}/results/ens", exist_ok=True)
json.dump({"args": vars(a), "per_image": rows}, open(f"{LLIE_ROOT}/results/ens/{a.model}_{a.data}_{a.ks}_{a.kb}.json", "w"), indent=1)
print(a.model, a.data, "ks", a.ks, "kb", a.kb, "noise", a.noise, "none %.3f ens %.3f gain %+.3f wins %d/%d" % (np.mean(g0), np.mean(ge), np.mean(ge) - np.mean(g0), sum(e > n for e, n in zip(ge, g0)), len(g0)))
