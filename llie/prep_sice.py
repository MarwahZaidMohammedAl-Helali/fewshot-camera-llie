"""SICE Part 2 -> long side 900 px. For each scene, exposures sorted by brightness; the two darkest are inputs
(e1 darkest, e2 second darkest), Label/<scene>.JPG is the reference. Scenes 1-30 = validation, rest = test."""
import os, numpy as np
from PIL import Image
LLIE_ROOT = os.environ.get("LLIE_ROOT", os.path.expanduser("~/llie"))  # data, code, weights, results live here
S = f"{LLIE_ROOT}/datasets/SICE-part2"; O = f"{LLIE_ROOT}/datasets/SICE2-900"
def load(p):
    im = Image.open(p); w, h = im.size; s = 900 / max(w, h); im.draft("RGB", (int(w * s) + 1, int(h * s) + 1))
    im = im.convert("RGB"); W, H = round(w * s), round(h * s)
    return im.resize((W - W % 8, H - H % 8), Image.BICUBIC)
for d in ["e1", "e2", "high"]: os.makedirs(f"{O}/{d}", exist_ok=True)
for sc in sorted([d for d in os.listdir(S) if d.isdigit()], key=int):
    fs = [f for f in os.listdir(f"{S}/{sc}") if f.split(".")[0].isdigit()]
    ims = [(f, load(f"{S}/{sc}/{f}")) for f in fs]
    ims.sort(key=lambda t: np.asarray(t[1]).mean())
    gt = load(f"{S}/Label/" + next(f for f in os.listdir(f"{S}/Label") if f.split(".")[0] == sc))
    for tag, (f, im) in zip(["e1", "e2"], ims[:2]):
        im.resize(gt.size, Image.BICUBIC).save(f"{O}/{tag}/{int(sc):03d}.png")
    gt.save(f"{O}/high/{int(sc):03d}.png")
print("done", len(os.listdir(f"{O}/high")))
# split: scenes 1-30 -> SICE-val (method development), the rest -> SICE-test
D = f"{LLIE_ROOT}/datasets"
for split, keep in (("SICE-val", lambda n: n <= 30), ("SICE-test", lambda n: n > 30)):
    for d in ["e1", "e2", "high"]:
        os.makedirs(f"{D}/{split}/{d}", exist_ok=True)
        for f in sorted(os.listdir(f"{O}/{d}")):
            if keep(int(f.split(".")[0])) and not os.path.exists(f"{D}/{split}/{d}/{f}"): os.symlink(f"{O}/{d}/{f}", f"{D}/{split}/{d}/{f}")
print("split done")
