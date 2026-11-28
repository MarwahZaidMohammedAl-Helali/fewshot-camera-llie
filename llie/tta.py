"""Exposure-consistent test-time adaptation (EC-TTA) for pretrained low-light enhancers.

For each unlabeled test image x:
  1. Estimate its noise level function var(I) = a*I + b in linear RGB.
  2. Build re-exposed copies x_k = Re(k * lin(x) + n_k), with the extra Poisson-Gaussian noise n_k chosen so
     that x_k has the noise a real capture at exposure k would have (k < 1). k > 1 copies are only scaled.
  3. Update a small parameter subset (normalisation + bias, ~0.1-0.2%) so that the student output for every copy
     matches the EMA-teacher output on the original image (exposure consistency) and keeps the teacher's
     Retinex reflectance (illumination-normalised chromaticity).
  4. Enhance x with the adapted student, then reset (episodic) or carry on (continual).
"""
import copy, math, random
import numpy as np, torch, torch.nn.functional as F

# ---------- sRGB <-> linear ----------
def srgb_to_lin(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

def lin_to_srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8) ** (1 / 2.4) - 0.055)

# ---------- noise level function ----------
def estimate_nlf(lin, bins=16):
    """Fit var = a*mu + b from local means and high-pass residual variance (Foi-style, simplified)."""
    k = torch.ones(1, 1, 3, 3) / 9
    g = lin.mean(1, keepdim=True) if lin.shape[1] == 3 else lin
    mu = F.conv2d(g, k, padding=1)
    res = (g - mu) * math.sqrt(9 / 8)                     # unbiased residual of a 3x3 box filter
    mu, r2 = mu.flatten(), (res ** 2).flatten()
    edges = torch.quantile(mu, torch.linspace(0, 0.98, bins + 1))
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mu >= lo) & (mu < hi)
        if m.sum() > 200:
            xs.append(mu[m].mean().item()); ys.append(torch.quantile(r2[m], 0.25).item())  # low quantile ~ flat areas
    if len(xs) < 3:
        return 1e-4, 1e-6
    A = np.stack([xs, np.ones(len(xs))], 1)
    a, b = np.linalg.lstsq(A, np.array(ys), rcond=None)[0]
    return float(max(a, 1e-6)), float(max(b, 1e-8))

def reexpose(x, k, a, b, gen=None):
    """x: Bx3xHxW sRGB in [0,1]. Returns a physically re-exposed sRGB copy at relative exposure k."""
    lin = srgb_to_lin(x)
    y = k * lin
    if k < 1:  # add the shot + read noise a real darker capture would have on top of the scaled noise
        var = (a * (k - k * k) * lin).clamp_min(0) + b * (1 - k * k)
        y = y + torch.randn(y.shape, generator=gen) * var.sqrt()
    return lin_to_srgb(y)

# ---------- losses ----------
def reflectance(y, eps=1e-3):
    """Retinex reflectance proxy: divide by a smooth illumination map (channel max, blurred)."""
    L = y.max(1, keepdim=True)[0]
    L = F.avg_pool2d(L, 15, 1, 7, count_include_pad=False)
    return y / (L + eps)

def ssim_loss(x, y):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mx, my = F.avg_pool2d(x, 7, 1, 3), F.avg_pool2d(y, 7, 1, 3)
    sx = F.avg_pool2d(x * x, 7, 1, 3) - mx ** 2
    sy = F.avg_pool2d(y * y, 7, 1, 3) - my ** 2
    sxy = F.avg_pool2d(x * y, 7, 1, 3) - mx * my
    s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sx + sy + C2))
    return 1 - s.mean()

# ---------- parameter selection ----------
def select_params(net, mode="normbias"):
    names = []
    for n, p in net.named_parameters():
        use = False
        if mode in ("normbias", "norm"):
            use = "norm" in n.lower() or "ln" in n.lower().split(".")
            if mode == "normbias": use = use or n.endswith("bias")
        elif mode == "all":
            use = True
        p.requires_grad_(use)
        if use: names.append(n)
    return [p for p in net.parameters() if p.requires_grad], names

class ECTTA:
    def __init__(self, net, factor, enhance_fn, steps=10, lr=1e-4, crop=256, ks=(1.0, 0.7, 0.5, 0.35),
                 k_bright=(), w_ssim=0.2, w_ret=0.5, ema=0.99, mode="normbias", episodic=True, seed=0,
                 anchor=0.0, target="mean", keep_exposure=False, fullview=False, post_rescale=False, micro=8):
        self.micro = micro
        self.target = target; self.keep_exposure = keep_exposure; self.fullview = fullview; self.post_rescale = post_rescale
        self.src = net; self.factor = factor; self.enh = enhance_fn
        self.steps, self.lr, self.crop, self.ks, self.kb = steps, lr, crop, ks, k_bright
        self.w_ssim, self.w_ret, self.ema, self.mode, self.episodic, self.anchor = w_ssim, w_ret, ema, mode, episodic, anchor
        self.seed = seed; self.src_state = copy.deepcopy(net.state_dict())
        self._reset()

    def _reset(self):
        self.src.load_state_dict(self.src_state)
        self.student = self.src
        self.teacher = copy.deepcopy(self.src).eval()
        self.frozen = copy.deepcopy(self.src).eval()
        for p in self.frozen.parameters(): p.requires_grad_(False)
        for p in self.teacher.parameters(): p.requires_grad_(False)
        self.params, self.names = select_params(self.student, self.mode)
        self.opt = torch.optim.Adam(self.params, lr=self.lr, betas=(0.9, 0.999))
        self.init = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def _ema_update(self):
        tp = dict(self.teacher.named_parameters())
        for n, p in self.student.named_parameters():
            if p.requires_grad: tp[n].mul_(self.ema).add_(p.detach(), alpha=1 - self.ema)

    def _crops(self, x, gen):
        B, C, H, W = x.shape; c = min(self.crop, H, W); c -= c % self.factor
        out = []
        if self.fullview:  # one global view (whole image, downscaled to a c x c box keeping aspect via centre pad-free resize)
            sc = c / max(H, W); h2, w2 = int(H * sc) // self.factor * self.factor, int(W * sc) // self.factor * self.factor
            g = F.interpolate(x, size=(h2, w2), mode="bilinear", antialias=True, align_corners=False)
            i = int(torch.randint(0, H - c + 1, (1,), generator=gen)); j = int(torch.randint(0, W - c + 1, (1,), generator=gen))
            return [g, x[..., i:i + c, j:j + c]]
        for _ in range(2):
            i = int(torch.randint(0, H - c + 1, (1,), generator=gen)); j = int(torch.randint(0, W - c + 1, (1,), generator=gen))
            out.append(x[..., i:i + c, j:j + c])
        return [torch.cat(out, 0)]

    def adapt_and_enhance(self, x, img_seed=0):
        if self.episodic: self._reset()
        gen = torch.Generator().manual_seed(self.seed * 100003 + img_seed)
        random.seed(self.seed * 100003 + img_seed)
        a, b = estimate_nlf(srgb_to_lin(x))
        self.student.train()
        for _ in range(self.steps):
          for xc in self._crops(x, gen):                # views of the same image
            copies = [reexpose(xc, k, a, b, gen) if k != 1.0 else xc for k in self.ks]
            copies += [lin_to_srgb(srgb_to_lin(xc) * k) for k in self.kb]
            inp = torch.cat(copies, 0)
            with torch.no_grad():
                if self.target == "orig":
                    tgt = self.enh(self.teacher, self.factor, xc)
                else:  # consensus: per-pixel mean (or median) of teacher outputs over all exposures
                    tall = torch.cat([self.enh(self.teacher, self.factor, c) for c in copies], 0).view(len(copies), *xc.shape)
                    tgt = tall.mean(0) if self.target == "mean" else tall.median(0)[0]
                    if self.keep_exposure:  # keep the source model's global exposure (per crop, per channel, linear)
                        ref = srgb_to_lin(self.enh(self.frozen, self.factor, xc)).mean((2, 3), keepdim=True)
                        cur = srgb_to_lin(tgt).mean((2, 3), keepdim=True)
                        tgt = lin_to_srgb(srgb_to_lin(tgt) * ref / cur.clamp_min(1e-4))
            self.opt.zero_grad()
            mb = self.micro  # copies per backward pass (gradient accumulation keeps memory bounded)
            for c0 in range(0, len(copies), mb):
                part = copies[c0:c0 + mb]; w = len(part) / len(copies)
                out = self.enh(self.student, self.factor, torch.cat(part, 0))
                T = tgt.repeat(len(part), 1, 1, 1)
                loss = F.l1_loss(out, T) + self.w_ssim * ssim_loss(out, T)
                if self.w_ret > 0:
                    loss = loss + self.w_ret * F.l1_loss(reflectance(out), reflectance(T))
                (w * loss).backward()
            if self.anchor > 0:
                (self.anchor * sum(((p - p0) ** 2).sum() for p, p0 in zip(self.params, self.init))).backward()
            self.opt.step(); self._ema_update()
        self.student.eval()
        with torch.no_grad():
            y = self.enh(self.student, self.factor, x)
            if self.post_rescale:  # restore the source model's global exposure on the final output
                ref = srgb_to_lin(self.enh(self.frozen, self.factor, x)).mean((2, 3), keepdim=True)
                y = lin_to_srgb(srgb_to_lin(y) * ref / srgb_to_lin(y).mean((2, 3), keepdim=True).clamp_min(1e-4))
            # label-free diagnostics used by the safety check: drift from the frozen source output,
            # and exposure inconsistency of source vs adapted model on fixed held-out crops/noise
            g2 = torch.Generator().manual_seed(999 + img_seed)
            xc = self._crops(x, g2)[-1]
            cps = torch.cat([reexpose(xc, k, a, b, g2) if k != 1.0 else xc for k in self.ks] +
                            [lin_to_srgb(srgb_to_lin(xc) * k) for k in self.kb], 0)
            def incons(net):
                o = torch.cat([self.enh(net, self.factor, c) for c in cps.split(xc.shape[0])], 0).view(-1, *xc.shape)
                return (o - o.mean(0, keepdim=True)).abs().mean().item()
            self.diag = {"u_src": incons(self.frozen), "u_tta": incons(self.student)}
            y_src = self.enh(self.frozen, self.factor, x)
            self.diag["drift"] = (y - y_src).abs().mean().item()
            self.diag["dmean"] = (y.mean() - y_src.mean()).item()
            return y
