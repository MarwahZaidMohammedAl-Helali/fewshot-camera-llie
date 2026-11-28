"""Dimma baseline (Kozlowski et al., Entropy 2024) on the same few-shot protocol as fewshot.py.
Starts from the authors' released stage-1 model (mdn-mixhq-{3,5}shot.ckpt) and runs their stage-2 fine-tune
(Adam lr 1e-5, cosine, batch 4, 256 crops, MSE + 0.1 LPIPS-VGG) on the same K support pairs fewshot.py picks.
Dimma needs the target lightness at test time; the authors take it from the ground truth (oracle). We report
that and a deployable variant that uses the mean target lightness of the K support pairs.
Resumable: saves model+optimiser every 50 steps (runs longer than the 2 h background limit continue on relaunch).
usage: python dimma_fs.py --support SICE-val-e1 --query SICE-test-e1 --K 5 --seed 0 --steps 300"""
import argparse, glob, json, math, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F, cv2, lpips
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers import UNet2DModel
from load_dimma import load_backbone
import metrics
from evaluate import PAIRED, gt_path
LLIE_ROOT = os.environ.get("LLIE_ROOT", os.path.expanduser("~/llie"))  # data, code, weights, results live here

p = argparse.ArgumentParser()
p.add_argument("--support"); p.add_argument("--query"); p.add_argument("--K", type=int, default=5)
p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=300)
p.add_argument("--qlimit", type=int, default=0); p.add_argument("--tag", default="")
p.add_argument("--budget", type=float, default=100, help="minutes before a clean exit (resume on next launch)")
a = p.parse_args(); torch.set_num_threads(4); T_START = time.time()
def out_of_time(): return time.time() - T_START > a.budget * 60
name = f"dimma_{a.support}_to_{a.query}_K{a.K}_s{a.seed}_st{a.steps}{a.tag}"
OUT = f"{LLIE_ROOT}/results/fewshot_dimma"; os.makedirs(f"{OUT}/ckpt", exist_ok=True)
if os.path.exists(f"{OUT}/{name}.json"): print("exists", name); sys.exit()

def rgb(path): return np.array(Image.open(path).convert("RGB"))
def retinex(img):  # img float [0,1] HxWx3, as in Dimma's pair_transform
    R = img / (img.sum(2, keepdims=True) + 1e-6); L = (img / (3 * R + 1e-6)).max(2); return R, L
def make_input(dark_u8):
    d = dark_u8.astype(np.float32) / 255; R, L = retinex(d)
    he = np.stack([cv2.equalizeHist(np.ascontiguousarray(dark_u8[..., c])) for c in range(3)], -1).astype(np.float32) / 255
    x = np.concatenate([d, he, R, L[..., None]], 2).transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(x)).float(), float(L.mean())
def lightness(u8): return float(retinex(u8.astype(np.float32) / 255)[1].mean())

def build():
    return UNet2DModel(in_channels=10, out_channels=3, block_out_channels=(64, 128, 256, 384), layers_per_block=2,
                       down_block_types=("ResnetDownsampleBlock2D",) * 4, up_block_types=("ResnetUpsampleBlock2D",) * 4,
                       add_attention=True, attention_head_dim=64)
def forward(net, x, s, t):  # Dimma forward with the sig_dim head
    ts = (1000 * (torch.as_tensor(t) - torch.as_tensor(s))).long().reshape(-1)
    return (torch.sigmoid(net(x, timestep=ts).sample) + x[:, :3]).clamp(0, 1)

# same support selection as fewshot.py
sl, sh = PAIRED[a.support]; sup = sorted(glob.glob(sl)); random.Random(12345).shuffle(sup)
sup = [sup[(a.seed * a.K + j) % len(sup)] for j in range(a.K)]
pairs = [(rgb(x), rgb(gt_path(x, sh))) for x in sup]
sup_light = float(np.mean([lightness(y) for _, y in pairs]))

net = build()
sd, _ = load_backbone(f"{LLIE_ROOT}/weights/dimma/mdn-mixhq-{3 if a.K <= 3 else 5}shot.ckpt")
ren = {"query.": "to_q.", "key.": "to_k.", "value.": "to_v.", "proj_attn.": "to_out.0."}
sd = {next((k.replace(o, n) for o, n in ren.items() if ".attentions." in k and o in k), k): v for k, v in sd.items()}
net.load_state_dict(sd, strict=True)
opt = torch.optim.Adam(net.parameters(), lr=1e-5, betas=(0.9, 0.99))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
ck = f"{OUT}/ckpt/{name}.pt"; it0, train_s = 0, 0.0
if os.path.exists(ck):
    st = torch.load(ck, map_location="cpu", weights_only=True)
    net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    it0, train_s = st["it"], st["train_s"]; print("resume at", it0, flush=True)
lp = lpips.LPIPS(net="vgg", verbose=False).eval()
for q in lp.parameters(): q.requires_grad_(False)
rng = random.Random(a.seed * 7919 + it0); net.train(); t0 = time.time()
for it in range(it0, a.steps):
    xs, ys, ss, ts = [], [], [], []
    for _ in range(4):
        d, l = rng.choice(pairs)
        if rng.random() < 0.5: d, l = d[:, ::-1], l[:, ::-1]
        H, W = d.shape[:2]; i, j = rng.randint(0, H - 256), rng.randint(0, W - 256)
        d, l = d[i:i + 256, j:j + 256], l[i:i + 256, j:j + 256]
        x, s = make_input(d); xs.append(x); ss.append(s); ts.append(lightness(l))
        ys.append(torch.from_numpy(l.transpose(2, 0, 1).copy()).float() / 255)
    x, y = torch.stack(xs), torch.stack(ys)
    out = forward(net, x, ss, ts)
    loss = F.mse_loss(out, y) + 0.1 * lp(2 * out - 1, 2 * y - 1).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if (it + 1) % 50 == 0 or it + 1 == a.steps:
        el = train_s + time.time() - t0
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "it": it + 1, "train_s": el}, ck + ".tmp")
        os.replace(ck + ".tmp", ck); print(f"step {it + 1} loss {loss.item():.4f} {el:.0f}s", flush=True)
        if out_of_time() and it + 1 < a.steps: print("BUDGET", name, "train", it + 1, flush=True); sys.exit(3)
train_s += time.time() - t0; net.eval()

def enhance(u8, tl):
    H, W = u8.shape[:2]; ph, pw = (-H) % 8, (-W) % 8
    x, s = make_input(np.pad(u8, ((0, ph), (0, pw), (0, 0)), mode="reflect"))
    with torch.no_grad(): o = forward(net, x[None], [s], [tl])[0, :, :H, :W]
    return (o.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
def gtm_psnr(y, gt):
    yy = np.clip(y.astype(np.float64) * (gt.mean() / max(y.mean(), 1e-6)), 0, 255).round().astype(np.uint8); return metrics.psnr(yy, gt)
ql, qh = PAIRED[a.query]; qs = sorted(glob.glob(ql)); sn = {os.path.basename(z) for z in sup}
qs = [q for q in qs if os.path.basename(q) not in sn]; qs = qs[:a.qlimit] if a.qlimit else qs
part = f"{OUT}/ckpt/{name}.jsonl"; rows = [json.loads(l) for l in open(part)] if os.path.exists(part) else []
done = {r["image"] for r in rows}
for q in qs:
    if os.path.basename(q) in done: continue
    if out_of_time(): print("BUDGET", name, "eval", len(rows), flush=True); sys.exit(3)
    x, gt = rgb(q), rgb(gt_path(q, qh)); r = {"image": os.path.basename(q)}
    for tag, tl in (("dimma_oracle", lightness(gt)), ("dimma_suplight", sup_light)):
        y = enhance(x, tl)
        for m, fn in (("psnr", metrics.psnr), ("gtmpsnr", gtm_psnr), ("ssim", metrics.ssim), ("de", metrics.ciede2000)): r[f"{tag}_{m}"] = fn(y, gt)
    rows.append(r); open(part, "a").write(json.dumps(r) + "\n"); print(r["image"], f"{r['dimma_oracle_psnr']:.2f} {r['dimma_suplight_psnr']:.2f}", flush=True)
summ = {k: metrics.bootstrap_ci([r[k] for r in rows]) for k in rows[0] if k != "image"}
json.dump({"args": vars(a), "support": [os.path.basename(s) for s in sup], "train_sec": train_s, "sup_light": sup_light,
           "summary": summ, "per_image": rows}, open(f"{OUT}/{name}.json", "w"), indent=1)
os.remove(ck); os.path.exists(part) and os.remove(part); print("DIMMA", name, f"train {train_s:.0f}s", " ".join(f"{k}={v[0]:.3f}" for k, v in summ.items()))
