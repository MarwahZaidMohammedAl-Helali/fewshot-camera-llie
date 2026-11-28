"""Full-reference and no-reference IQA metrics, plus bootstrap CIs and paired tests."""
import numpy as np, cv2, torch
from skimage.color import rgb2lab, deltaE_ciede2000

def psnr(a, b):  # uint8 HxWx3
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 20 * np.log10(255.0 / np.sqrt(mse))

def _ssim(img1, img2):  # BasicSR / Retinexformer definition (Gaussian 11, sigma 1.5)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    img1, img2 = img1.astype(np.float64), img2.astype(np.float64)
    k = cv2.getGaussianKernel(11, 1.5); win = np.outer(k, k.transpose())
    mu1 = cv2.filter2D(img1, -1, win)[5:-5, 5:-5]; mu2 = cv2.filter2D(img2, -1, win)[5:-5, 5:-5]
    s1 = cv2.filter2D(img1 ** 2, -1, win)[5:-5, 5:-5] - mu1 ** 2
    s2 = cv2.filter2D(img2 ** 2, -1, win)[5:-5, 5:-5] - mu2 ** 2
    s12 = cv2.filter2D(img1 * img2, -1, win)[5:-5, 5:-5] - mu1 * mu2
    return (((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))).mean()

def ssim(a, b):
    return float(np.mean([_ssim(a[..., i], b[..., i]) for i in range(3)]))

def ciede2000(a, b):
    return float(np.mean(deltaE_ciede2000(rgb2lab(a), rgb2lab(b))))

class Perceptual:
    def __init__(self):
        import lpips, pyiqa
        self.lp = lpips.LPIPS(net="alex", verbose=False).eval()
        self.niqe = pyiqa.create_metric("niqe", device="cpu")
    @torch.no_grad()
    def lpips(self, a, b):
        t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float() / 127.5 - 1
        return float(self.lp(t(a), t(b)))
    @torch.no_grad()
    def niqe_score(self, a):
        return float(self.niqe(torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255))

def bootstrap_ci(x, n=10000, alpha=0.05, seed=0):
    x = np.asarray(x); rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))

def wilcoxon_holm(pairs):
    """pairs: dict name -> (a, b) per-image scores. Returns Holm-adjusted p-values."""
    from scipy.stats import wilcoxon
    raw = {k: wilcoxon(a, b).pvalue for k, (a, b) in pairs.items()}
    order = sorted(raw, key=raw.get); m = len(order); adj, run = {}, 0
    for i, k in enumerate(order):
        run = max(run, min(1, (m - i) * raw[k])); adj[k] = run
    return raw, adj
