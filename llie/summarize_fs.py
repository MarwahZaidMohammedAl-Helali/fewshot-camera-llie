import json,glob,collections,numpy as np,sys
from scipy.stats import wilcoxon
import os
LLIE_ROOT = os.environ.get("LLIE_ROOT", os.path.expanduser("~/llie"))  # data, code, weights, results live here
G=collections.defaultdict(list)
for f in glob.glob(f'{LLIE_ROOT}/results/fewshot/*_main.json'):
    d=json.load(open(f)); a=d['args']; G[(a['model'],a['query'],a['K'])].append(d)
out=[]
for k in sorted(G):
    v=G[k]; m=lambda key: np.mean([np.mean([r[key] for r in d['per_image']]) for d in v]); sd=lambda key: np.std([np.mean([r[key] for r in d['per_image']]) for d in v])
    fs=np.concatenate([[r['fs_psnr'] for r in d['per_image']] for d in v]); no=np.concatenate([[r['none_psnr'] for r in d['per_image']] for d in v])
    cu=np.concatenate([[r['curve_psnr'] for r in d['per_image']] for d in v])
    line='%s %s K%d n=%d | none %.2f | curve %.2f | fs %.2f±%.2f | gtm %.2f->%.2f | ssim %.3f->%.3f | dE %.2f->%.2f | p(fs>none) %.1e p(fs>curve) %.1e'%(k[0],k[1],k[2],len(v),m('none_psnr'),m('curve_psnr'),m('fs_psnr'),sd('fs_psnr'),m('none_gtmpsnr'),m('fs_gtmpsnr'),m('none_ssim'),m('fs_ssim'),m('none_de'),m('fs_de'),wilcoxon(fs,no).pvalue,wilcoxon(fs,cu).pvalue)
    print(line); out.append(line)
open(f'{LLIE_ROOT}/results/fewshot_summary.txt','w').write("\n".join(out)+"\n")
