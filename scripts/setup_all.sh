#!/bin/bash
# Rebuilds the full CVIU LLIE experiment ground from scratch (about 15 GB, 15-20 min).
# Needs these hosts allowed: drive.google.com, drive.usercontent.google.com, huggingface.co and its CDN hosts, PyPI, github.com.
set -e
R=${LLIE_ROOT:-$HOME/llie}; mkdir -p $R/{data,code,weights,results}; cd $R
gd() { curl -sL --retry 4 -o "$2" "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"; }
# Python env (CPU)
python3 -m venv .venv; . .venv/bin/activate; pip -q install torch torchvision huggingface_hub lpips pyiqa scikit-image opencv-python-headless einops timm scipy pandas tqdm pyyaml matplotlib kornia safetensors unrar-cffi pillow diffusers omegaconf albumentations safetensors
# Datasets (sources: Retinexformer README for LOL; ExDark official README; FLOL README for DARK FACE and the 5 unpaired sets;
# PSENet README for SICE Part 2; SCUF/GEFU Hugging Face repo for the LSRW test pairs)
cd data
gd 1L-kqSQyrmMueBh_ziWoPFhfsAh50h20H LOL-v1.zip
gd 1Ou9EljYZW8o5dbDCf9R34FS8Pd8kEp2U LOL-v2.zip
gd 1BHmPgu8EsHoFDDkMGLVoXIlCth2dW6Yx ExDark.zip
gd 1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i ExDark_Annno.zip
gd 10W3TDvEAlZfEt88hMxoEuRULr42bIV7s DarkFace.zip
gd 1OvHuzPBZRBMDWV5AKI-TtIxPCYY8EW70 Unpaired5.zip
gd 16VoHNPAZ5Js19zspjFOsKiGRrfkDgHoN SICE_part2.rar
curl -sL --retry 4 -o SCUF_unpaired.zip https://huggingface.co/wangsen99/GEFU/resolve/main/SCUF/unpaired_data.zip
for z in LOL-v1 LOL-v2 ExDark ExDark_Annno DarkFace Unpaired5 SCUF_unpaired; do unzip -q -o $z.zip -x "__MACOSX/*"; done
mkdir -p SICE/SICE_part2 && python -c "from unrar.cffi import rarfile;import os
rf=rarfile.RarFile('SICE_part2.rar')
for n in rf.namelist():
    p=os.path.join('SICE/SICE_part2',n.replace(chr(92),'/'))
    if n.endswith('/') or '.' not in os.path.basename(n): os.makedirs(p,exist_ok=True); continue
    os.makedirs(os.path.dirname(p),exist_ok=True); open(p,'wb').write(rf.read(n))"
rm -f DarkFace.zip SICE_part2.rar
cd ../code
for r in caiyuanhao1998/Retinexformer Fediory/HVI-CIDNet DeniJsonC/PPformer cidautai/DarkIR mcpaulgeorge/MOCFormer cs-chan/Exclusively-Dark-Image-Dataset; do git clone -q --depth 1 https://github.com/$r || true; done
mkdir -p DarkIR_space/archs/nafnet_utils; cd DarkIR_space
for f in app.py archs/DarkIR.py archs/__init__.py archs/arch_model.py archs/arch_util.py archs/arch_util_freq.py archs/nafnet_utils/arch_model.py archs/nafnet_utils/arch_util.py archs/nafnet_utils/local_arch.py archs/network.py; do curl -sL -o $f https://huggingface.co/spaces/Cidaut/DarkIR/resolve/main/$f; done
cd $R/weights
for f in LOL_v1.pth LOL_v2_real.pth; do curl -sL -o retinexformer_$f https://huggingface.co/CaiYuanhao/Retinexformer/resolve/main/$f; done
for m in HVI-CIDNet-LOLv1-wperc HVI-CIDNet-LOLv2-real-bestPSNR HVI-CIDNet-Generalization; do mkdir -p $m; for f in config.json model.safetensors; do curl -sL -o $m/$f https://huggingface.co/Fediory/$m/resolve/main/$f; done; done
curl -sL -o DarkIR_384.pt https://huggingface.co/spaces/Cidaut/DarkIR/resolve/main/DarkIR_384.pt
echo "Now run: bash scripts/make_links.sh && python llie/prep_sice.py && python llie/prep_noisy_val.py"
