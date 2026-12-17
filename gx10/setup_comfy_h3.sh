#!/usr/bin/env bash
# ComfyUI + MiniMax H3 (FL2VA NVFP4) + pi-H3 1.5 + audio lock on a GX10 / DGX Spark (GB10, Ubuntu 24.04, CUDA 13).
# Verified 2026-12-17 on gx10-27d0. Runs as a systemd user service on :8188 (needs `loginctl enable-linger`).
# Notes:
#  - uv's managed Python is required: the system python3 has no Python.h and Triton then fails to build cuda_utils.
#  - The NVFP4 FL2VA runs natively through comfy-kitchen's CUDA backend (torch cu130 on sm_121).
set -euo pipefail
COMFY_REV=054b3ffae6          # ComfyUI 0.49.0
PIFLOW_REV=9aa641c            # Lakonik/ComfyUI-piFlow (pi-H3 1.5)
AUDIODRIVE_REV=d30896c        # lebao-arch/comfyui-h3-audio-drive-auto (H3AudioDriveAuto lock_source)
export PATH=$HOME/.local/bin:$PATH
command -v uv >/dev/null || pip3 install --user --break-system-packages uv
cd ~
[ -d ComfyUI ] || git clone https://github.com/comfyanonymous/ComfyUI.git
git -C ComfyUI checkout -q $COMFY_REV
cd ComfyUI/custom_nodes
[ -d ComfyUI-piFlow ] || git clone https://github.com/Lakonik/ComfyUI-piFlow.git
[ -d comfyui-h3-audio-drive-auto ] || git clone https://github.com/lebao-arch/comfyui-h3-audio-drive-auto.git
git -C ComfyUI-piFlow checkout -q $PIFLOW_REV
git -C comfyui-h3-audio-drive-auto checkout -q $AUDIODRIVE_REV
cd ~/ComfyUI
uv python install 3.12
[ -d .venv ] || uv venv --managed-python -p 3.12 .venv
uv pip install -p .venv/bin/python torch==2.14.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
uv pip install -p .venv/bin/python -r requirements.txt soundfile
for d in custom_nodes/*/; do [ -f $d/requirements.txt ] && uv pip install -p .venv/bin/python -r $d/requirements.txt; done

# weights (~33 GB)
M=~/ComfyUI/models; C=https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main
mkdir -p $M/diffusion_models/minimax_h3
get(){ [ -s "$1" ] || curl -L -C - --retry 10 -o "$1" "$2"; }
get $M/diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_nvfp4_all.safetensors https://huggingface.co/MATLOWAI/minimax-h3-nvfp4/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_nvfp4_all.safetensors
get $M/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors $C/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
get $M/vae/minimax_h3_audio_vae_fp32.safetensors $C/vae/minimax_h3_audio_vae_fp32.safetensors
get $M/vae/minimax_h3_video_vae_int8_convrot.safetensors $C/vae/minimax_h3_video_vae_int8_convrot.safetensors
for s in 2 4; do get $M/loras/pi_h3_1_5_${s}step_adapter.safetensors https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_1_5_${s}step_adapter/diffusion_pytorch_model.safetensors; done

mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/comfyui.service <<UNIT
[Unit]
Description=ComfyUI (H3) :8188
After=network-online.target
[Service]
WorkingDirectory=%h/ComfyUI
ExecStart=%h/ComfyUI/.venv/bin/python main.py --listen 0.0.0.0 --port 8188
Restart=on-failure
RestartSec=10
[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload && systemctl --user enable --now comfyui
echo "ComfyUI on :8188 — test from the Mac: tools/comfy_flat2v.py or h3talk --backend comfy"
