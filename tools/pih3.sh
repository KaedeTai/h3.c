#!/bin/bash
# pi-H3 1.5 DWD on h3.c: h3 denoises (4 steps, pi schedule) and dumps the final hidden states + audio,
# tools/pih3_dwd.py decodes pixels with the DWD head (no video VAE).
#   tools/pih3.sh OUT.mp4 [h3 args...]   e.g. tools/pih3.sh outputs/a.mp4 -p "..." --width 864 --height 480 --frames 49
set -e
cd "$(dirname "$0")/.."
out=$1; shift
bundle=${PIH3_BUNDLE:-./MiniMax-H3-pi15-dwd4}
adapter=${PIH3_ADAPTER:-$HOME/models/loras/h3/pi-h3-1.5/pi_h3_1_5_4step_dwd_adapter/diffusion_pytorch_model.safetensors}
steps=${PIH3_STEPS:-4}
case $steps in 4) base=1,0.7142857,0.4285714,0.1428571 ;; 2) base=1,0.3333333 ;; *) echo "PIH3_STEPS must be 2 or 4"; exit 2 ;; esac
prefix=$(mktemp -d)/dwd
t0=$(date +%s)
H3_SIGMA_BASE=$base H3_DWD_DUMP=$prefix ./h3 -d "$bundle" --steps $steps "$@" -o "$out"
t1=$(date +%s)
$HOME/.venv/bin/python tools/pih3_dwd.py "$prefix" "$adapter" "$bundle/FL2VA/transformer" "$out"
echo "pih3: h3 $((t1-t0))s, DWD+mux $(( $(date +%s)-t1 ))s, total $(( $(date +%s)-t0 ))s"
rm -rf "$(dirname "$prefix")"
