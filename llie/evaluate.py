"""Evaluate a pretrained backbone on a paired test set.
usage: python evaluate.py --model retinexformer --ckpt LOL_v1 --data LOLv1-test [--save DIR]"""
import argparse, glob, os, json, time, sys
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import llie_models as models, metrics
LLIE_ROOT = os.environ.get("LLIE_ROOT", os.path.expanduser("~/llie"))  # data, code, weights, results live here
S = f"{LLIE_ROOT}/datasets"
PAIRED = {  # name: (low glob, high dir)
    "LOLv1-test": (f"{S}/LOLv1-test/input/*", f"{S}/LOLv1-test/target"),
    "LOLv2-real": (f"{S}/LOLv2-real/Test/Low/*", f"{S}/LOLv2-real/Test/Normal"),
    "LOLv2-syn": (f"{S}/LOLv2-syn/Test/Low/*", f"{S}/LOLv2-syn/Test/Normal"),
    "LSRW-Huawei": (f"{S}/LSRW-Huawei/low/*", f"{S}/LSRW-Huawei/high"),
    "LSRW-Nikon": (f"{S}/LSRW-Nikon/low/*", f"{S}/LSRW-Nikon/high"),
    # SICE Part 2 resized to long side 900; e1 = darkest, e2 = second-darkest exposure; scenes 1-30 = validation
    "SICE-val-e1": (f"{S}/SICE-val/e1/*", f"{S}/SICE-val/high"), "SICE-val-e2": (f"{S}/SICE-val/e2/*", f"{S}/SICE-val/high"),
    "SICE-valnoisy": (f"{S}/SICE-valnoisy/low/*", f"{S}/SICE-valnoisy/high"),
    "SICE-test-e1": (f"{S}/SICE-test/e1/*", f"{S}/SICE-test/high"), "SICE-test-e2": (f"{S}/SICE-test/e2/*", f"{S}/SICE-test/high"),
}
def gt_path(low, hdir):
    b = os.path.basename(low)
    cand = [os.path.join(hdir, b), os.path.join(hdir, b.replace("low", "normal"))]
    return next(c for c in cand if os.path.exists(c))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--ckpt", default=None)
    p.add_argument("--data", required=True); p.add_argument("--save", default=None)
    p.add_argument("--no-perceptual", action="store_true"); p.add_argument("--threads", type=int, default=4)
    a = p.parse_args(); torch.set_num_threads(a.threads)
    net, fac = models.LOADERS[a.model](*( [a.ckpt] if a.ckpt else []))
    perc = None if a.no_perceptual else metrics.Perceptual()
    lows, hdir = PAIRED[a.data]; rows = []; t0 = time.time()
    for low in sorted(glob.glob(lows)):
        x = torch.from_numpy(np.asarray(Image.open(low).convert("RGB"))).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad(): y = models.enhance(net, fac, x)
        out = (y[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        gt = np.asarray(Image.open(gt_path(low, hdir)).convert("RGB"))
        r = {"image": os.path.basename(low), "psnr": metrics.psnr(out, gt), "ssim": metrics.ssim(out, gt),
             "ciede2000": metrics.ciede2000(out, gt)}
        if perc: r["lpips"] = perc.lpips(out, gt); r["niqe"] = perc.niqe_score(out)
        rows.append(r)
        if a.save: os.makedirs(a.save, exist_ok=True); Image.fromarray(out).save(os.path.join(a.save, os.path.basename(low)))
    summ = {k: metrics.bootstrap_ci([r[k] for r in rows]) for k in rows[0] if k != "image"}
    res = {"model": a.model, "ckpt": a.ckpt, "data": a.data, "n": len(rows), "sec_per_img": (time.time() - t0) / len(rows),
           "summary_mean_ci95": summ, "per_image": rows}
    os.makedirs(f"{LLIE_ROOT}/results", exist_ok=True)
    out = f"{LLIE_ROOT}/results/{a.model}_{a.ckpt}_{a.data}.json"; json.dump(res, open(out, "w"), indent=1)
    print(a.model, a.ckpt, a.data, len(rows), " ".join(f"{k}={v[0]:.4f}[{v[1]:.3f},{v[2]:.3f}]" for k, v in summ.items()), f"{res['sec_per_img']:.2f}s/img")
if __name__ == "__main__": main()
