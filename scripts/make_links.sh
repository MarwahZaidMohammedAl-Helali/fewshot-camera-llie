#!/bin/bash
R=${LLIE_ROOT:-$HOME/llie}; D=$R/data; S=$R/datasets; mkdir -p $S/LSRW-Huawei/{low,high} $S/LSRW-Nikon/{low,high} $S/DarkFace
ln -sfn $D/LOLv1/Test $S/LOLv1-test; ln -sfn $D/LOLv1/Train $S/LOLv1-train; ln -sfn $D/LOLv2/Real_captured $S/LOLv2-real; ln -sfn $D/LOLv2/Synthetic $S/LOLv2-syn
for f in $D/unpaired_data/test_lsrw/*; do b=$(basename $f); case $b in 2*) c=Huawei;; 3*) c=Nikon;; esac; ln -sf $f $S/LSRW-$c/low/$b; ln -sf $D/unpaired_data/gt_lsrw/$b $S/LSRW-$c/high/$b; done
ln -sfn $D/SICE/SICE_part2/Dataset_Part2 $S/SICE-part2; ln -sfn $D/ExDark $S/ExDark-images; ln -sfn $D/ExDark_Annno $S/ExDark-labels
ln -sfn $D/image $S/DarkFace/image; ln -sfn $D/label $S/DarkFace/label; ln -sfn $D/Test $S/Unpaired
