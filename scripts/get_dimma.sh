#!/bin/bash
# Dimma baseline (Kozlowski et al., Entropy 2024): the authors' released stage-1 checkpoints from their Google Drive.
# Loaded with torch's restricted unpickler (llie/load_dimma.py), never with weights_only=False.
set -e; R=${LLIE_ROOT:-$HOME/llie}; mkdir -p $R/weights/dimma; cd $R/weights/dimma
gd() { curl -sL --retry 4 -o "$2" "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"; }
gd 1ywbSxAqOwBq_OiaL7VBJJqfOl0k9lNQH mdn-mixhq-3shot.ckpt
gd 104v9gnWXXddCKqdAcZiXPXkCeRCoJoMD mdn-mixhq-5shot.ckpt
ls -la
