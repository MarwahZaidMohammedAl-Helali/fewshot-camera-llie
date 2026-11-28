"""Few-shot camera adaptation feasibility: fine-tune a pretrained enhancer on K reference pairs from the target
camera/dataset, evaluate on held-out images of the same camera.
usage: python fewshot.py --model cidnet --ckpt HVI-CIDNet-LOLv1-wperc --support SICE-val-e1 --query SICE-test-e1 --K 5"""
import argparse, glob, json, os, random, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
import llie_models as M, metrics
from evaluate import PAIRED, gt_path
from tta import ssim_loss
LLIE_ROOT = os.environ.get("LLIE_ROOT", os.path.expanduser("~/llie"))  # data, code, weights, results live here

def load(p): return torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1)[None].float() / 255
def u8(y): return (y[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)

p = argparse.ArgumentParser()
p.add_argument("--model"); p.add_argument("--ckpt"); p.add_argument("--support"); p.add_argument("--query")
p.add_argument("--K", type=int, default=5); p.add_argument("--steps", type=int, default=150); p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--crop", type=int, default=256); p.add_argument("--bs", type=int, default=2); p.add_argument("--seed", type=int, default=0)
p.add_argument("--qlimit", type=int, default=0); p.add_argument("--tag", default="")
p.add_argument("--mode", default="all"); p.add_argument("--anchor", type=float, default=0.0)
a = p.parse_args(); torch.set_num_threads(4); torch.manual_seed(a.seed); random.seed(a.seed)
net, f = M.LOADERS[a.model](a.ckpt)
sl, sh = PAIRED[a.support]; sup = sorted(glob.glob(sl)); random.Random(12345).shuffle(sup)
sup = [sup[(a.seed * a.K + j) % len(sup)] for j in range(a.K)]  # seed s takes the s-th disjoint block of K pairs
pairs = [(load(x), load(gt_path(x, sh))) for x in sup]
from tta import select_params
params, _ = select_params(net, a.mode); init = [q.detach().clone() for q in params]
opt = torch.optim.Adam(params, lr=a.lr); net.train(); t0 = time.time()
for it in range(a.steps):
    xs, ys = [], []
    for _ in range(a.bs):
        x, y = random.choice(pairs); H, W = x.shape[-2:]; c = min(a.crop, H, W) // 8 * 8
        i, j = random.randint(0, H - c), random.randint(0, W - c)
        xc, yc = x[..., i:i + c, j:j + c], y[..., i:i + c, j:j + c]
        if random.random() < 0.5: xc, yc = xc.flip(-1), yc.flip(-1)
        xs.append(xc); ys.append(yc)
    out = M.enhance(net, f, torch.cat(xs)); tgt = torch.cat(ys)
    loss = F.l1_loss(out, tgt) + 0.2 * ssim_loss(out, tgt)
    if a.anchor > 0: loss = loss + a.anchor * sum(((q - q0) ** 2).sum() for q, q0 in zip(params, init))  # L2-SP
    opt.zero_grad(); loss.backward(); opt.step()
train_s = time.time() - t0; net.eval()
src, _ = M.LOADERS[a.model](a.ckpt)
def fit_curve(pairs_):
    xs, ys = [], []
    with torch.no_grad():
        for x, y in pairs_:
            xs.append(u8(M.enhance(src, f, x)).reshape(-1, 3)); ys.append((y[0].permute(1, 2, 0).numpy() * 255).round().reshape(-1, 3))
    X, Y = np.concatenate(xs), np.concatenate(ys); lut = np.zeros((256, 3))
    for c in range(3):
        s_ = np.bincount(X[:, c], weights=Y[:, c], minlength=256); n_ = np.bincount(X[:, c], minlength=256)
        v = np.where(n_ > 0, s_ / np.maximum(n_, 1), np.nan); idx = np.arange(256); ok = ~np.isnan(v)
        v = np.interp(idx, idx[ok], v[ok]); lut[:, c] = np.maximum.accumulate(v)
    return lut.clip(0, 255).round().astype(np.uint8)
LUT = fit_curve(pairs)
ql, qh = PAIRED[a.query]; qs = sorted(glob.glob(ql)); qs = [q for q in qs if os.path.basename(q) not in {os.path.basename(z) for z in sup}]  # never test on support images
qs = qs[:a.qlimit] if a.qlimit else qs
def gtm_psnr(y, gt):  # GT-mean PSNR: rescale output to the reference's mean grey level first (tone-agnostic view)
    yy = np.clip(y.astype(np.float64) * (gt.mean() / max(y.mean(), 1e-6)), 0, 255).round().astype(np.uint8)
    return metrics.psnr(yy, gt)
rows = []
for x in qs:
    xi, gt = load(x), np.array(Image.open(gt_path(x, qh)).convert("RGB"))
    cdir = f"{LLIE_ROOT}/results/src_cache/{a.model}_{a.ckpt}_{a.query}"; os.makedirs(cdir, exist_ok=True)
    cp = f"{cdir}/{os.path.splitext(os.path.basename(x))[0]}.png"   # source-model output is identical across runs: cache it
    with torch.no_grad():
        if os.path.exists(cp): y0 = np.array(Image.open(cp))
        else: y0 = u8(M.enhance(src, f, xi)); Image.fromarray(y0).save(cp)
        y1 = u8(M.enhance(net, f, xi))
    yc = np.stack([LUT[y0[..., c], c] for c in range(3)], -1)
    rows.append({"image": os.path.basename(x), **{f"{t}_{m}": fn(y, gt) for t, y in (("none", y0), ("curve", yc), ("fs", y1))
                 for m, fn in (("psnr", metrics.psnr), ("gtmpsnr", gtm_psnr), ("ssim", metrics.ssim), ("de", metrics.ciede2000))}})
summ = {k: metrics.bootstrap_ci([r[k] for r in rows]) for k in rows[0] if k != "image"}
os.makedirs(f"{LLIE_ROOT}/results/fewshot", exist_ok=True)
name = f"{a.model}_{a.support}_to_{a.query}_K{a.K}_s{a.seed}_{a.mode}_st{a.steps}_an{a.anchor}{a.tag}.json"
json.dump({"args": vars(a), "support": [os.path.basename(s) for s in sup], "train_sec": train_s, "summary": summ, "per_image": rows},
          open(f"{LLIE_ROOT}/results/fewshot/{name}", "w"), indent=1)
print("FEWSHOT", name, f"train {train_s:.0f}s", " ".join(f"{k}={v[0]:.3f}" for k, v in summ.items()))
