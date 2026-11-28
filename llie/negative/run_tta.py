"""Compare no adaptation, exposure ensemble (no training) and EC-TTA on a paired target set.
usage: python run_tta.py --model cidnet --ckpt HVI-CIDNet-LOLv1-wperc --data SICE-val-e1 --seed 0 [--limit 10] [hyper-params]"""
import argparse, glob, json, os, sys, time
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import llie_models as M, metrics
from evaluate import PAIRED, gt_path
from tta import ECTTA, reexpose, estimate_nlf, srgb_to_lin
LLIE_ROOT = os.environ.get("LLIE_ROOT", os.path.expanduser("~/llie"))  # data, code, weights, results live here

def u8(y): return (y[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--ckpt", default=None); p.add_argument("--data", required=True)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--steps", type=int, default=10); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ks", default="1.0,0.7,0.5,0.35"); p.add_argument("--kb", default="")
    p.add_argument("--w_ssim", type=float, default=0.2); p.add_argument("--w_ret", type=float, default=0.5)
    p.add_argument("--ema", type=float, default=0.99); p.add_argument("--mode", default="normbias")
    p.add_argument("--target", default="mean"); p.add_argument("--crop", type=int, default=256)
    p.add_argument("--continual", action="store_true"); p.add_argument("--tag", default="")
    p.add_argument("--no-ensemble", action="store_true"); p.add_argument("--keep_exposure", action="store_true")
    p.add_argument("--fullview", action="store_true"); p.add_argument("--post_rescale", action="store_true")
    p.add_argument("--micro", type=int, default=8)
    a = p.parse_args(); torch.set_num_threads(4); torch.manual_seed(a.seed)
    net, fac = M.LOADERS[a.model](*([a.ckpt] if a.ckpt else []))
    ks = tuple(float(k) for k in a.ks.split(",")); kb = tuple(float(k) for k in a.kb.split(",")) if a.kb else ()
    tta = ECTTA(net, fac, M.enhance, steps=a.steps, lr=a.lr, crop=a.crop, ks=ks, k_bright=kb, w_ssim=a.w_ssim,
                w_ret=a.w_ret, ema=a.ema, mode=a.mode, episodic=not a.continual, seed=a.seed, target=a.target, keep_exposure=a.keep_exposure, fullview=a.fullview, post_rescale=a.post_rescale, micro=a.micro)
    print(f"adapting {len(tta.names)} tensors, {sum(q.numel() for q in tta.params)} params "
          f"({100 * sum(q.numel() for q in tta.params) / sum(q.numel() for q in net.parameters()):.2f}%)", flush=True)
    lows, hd = PAIRED[a.data]; files = sorted(glob.glob(lows)); files = files[:a.limit] if a.limit else files
    name = f"{a.model}_{a.data}_s{a.seed}{('_' + a.tag) if a.tag else ''}.json"
    os.makedirs(f"{LLIE_ROOT}/results/tta/partial", exist_ok=True)
    part = f"{LLIE_ROOT}/results/tta/partial/{name}l"   # one JSON row per finished image (resumable)
    rows = [json.loads(l) for l in open(part)] if os.path.exists(part) else []
    done = {r["image"] for r in rows}; t0 = time.time()
    for i, low in enumerate(files):
        if os.path.basename(low) in done: continue
        x = torch.from_numpy(np.array(Image.open(low).convert("RGB"))).permute(2, 0, 1)[None].float() / 255
        gt = np.array(Image.open(gt_path(low, hd)).convert("RGB"))
        r = {"image": os.path.basename(low)}
        tta._reset() if not a.continual or i == 0 else None
        with torch.no_grad():
            y0 = u8(M.enhance(tta.teacher, fac, x))
            if not a.no_ensemble:
                aa, bb = estimate_nlf(srgb_to_lin(x)); g = torch.Generator().manual_seed(a.seed * 100003 + i)
                ys = [M.enhance(tta.teacher, fac, reexpose(x, k, aa, bb, g) if k != 1 else x) for k in ks]
                ye = u8(torch.stack(ys).mean(0))
        y1 = u8(tta.adapt_and_enhance(x, img_seed=i))
        for tag, y in (("none", y0), ("ens", None if a.no_ensemble else ye), ("ectta", y1)):
            if y is None: continue
            r[f"{tag}_psnr"] = metrics.psnr(y, gt); r[f"{tag}_ssim"] = metrics.ssim(y, gt); r[f"{tag}_de"] = metrics.ciede2000(y, gt)
        r.update(tta.diag); rows.append(r)
        with open(part, "a") as fh: fh.write(json.dumps(r) + "\n")
        print(i, r["image"], " ".join(f"{k}={v:.3f}" for k, v in r.items() if k.endswith("psnr")), f"{time.time() - t0:.0f}s", flush=True)
    keys = [k for k in rows[0] if k.split("_")[-1] in ("psnr", "ssim", "de")]
    summ = {k: metrics.bootstrap_ci([r[k] for r in rows], seed=a.seed) for k in keys}
    res = {"args": vars(a), "n": len(rows), "summary": summ, "per_image": rows}
    os.makedirs(f"{LLIE_ROOT}/results/tta", exist_ok=True)
    json.dump(res, open(f"{LLIE_ROOT}/results/tta/{name}", "w"), indent=1)
    print("SUMMARY", name, " ".join(f"{k}={v[0]:.3f}" for k, v in summ.items()))

if __name__ == "__main__": main()
