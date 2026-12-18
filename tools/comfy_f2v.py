#!/usr/bin/env python3
"""F2V on the GX10 ComfyUI: MiniMax H3 FL2VA, first frame only, no voice -- the model also writes the
ambient soundtrack.  Optional SoL-Refiner 2x on the Mac (~/bin/h3refine).

  comfy_f2v.py -i first.jpg --direction "..." --soundscape "sea wind" --size 608x768 --seconds 5 \
      --steps 4 --seed 42 [--refine] -o out.mp4
"""
import argparse, json, os, subprocess, sys, time, uuid, urllib.parse, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comfy_flat2v import DEFAULT_HOST, frames_for, upload

FPS = 24


def build_prompt(img, text, w, h, length, seed, steps, unet, tau):
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "Load LakonLab Adapter", "inputs": {"model": ["1", 0], "adapter_name": f"pi_h3_1_5_{steps}step_adapter.safetensors", "adapter_strength": 1.0}},
        "3": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["2", 0], "shift_video": 12.0, "shift_audio": 3.0}},
        "4": {"class_type": "BlockSparseAttention", "inputs": {
            "model": ["3", 0], "selection": "sol-attn", "selection.tau": tau, "start_percent": 0.0,
            "end_percent": 1.0, "dense_blocks": "0, 1", "min_tokens": 12288, "extra_tokens": 0,
            "sink_conditioning": "exact_kv_and_rows", "verbose": False}},
        "5": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax"}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "8": {"class_type": "LoadImage", "inputs": {"image": img}},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["5", 0], "vae": ["6", 0], "prompt": text, "width": w, "height": h,
            "length": length, "first_frame": ["8", 0]}},
        "12": {"class_type": "pi-Flow Scheduler", "inputs": {"model": ["4", 0], "steps": steps, "min_raw_t": 0.0,
                                                           "max_raw_t": 1.0, "final_step_size_scale": 0.5}},
        "13": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "14": {"class_type": "BasicGuider", "inputs": {"model": ["4", 0], "conditioning": ["10", 0]}},
        "15": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "16": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["15", 0], "guider": ["14", 0], "sampler": ["13", 0], "sigmas": ["12", 0], "latent_image": ["10", 1]}},
        "17": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["16", 0]}},
        "18": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["6", 0]}},
        "19": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["17", 1], "vae": ["7", 0]}},
        "20": {"class_type": "CreateVideo", "inputs": {"images": ["18", 0], "fps": float(FPS), "audio": ["19", 0]}},
        "21": {"class_type": "SaveVideo", "inputs": {"video": ["20", 0], "filename_prefix": "f2v/take",
                                                    "format": "mp4", "format.codec": "h264"}},
    }
    return g


def run(host, g, tag):
    req = urllib.request.Request(host + "/prompt", json.dumps({"prompt": g, "client_id": tag}).encode(),
                                 {"Content-Type": "application/json"})
    try:
        pid = json.load(urllib.request.urlopen(req, timeout=60))["prompt_id"]
    except urllib.error.HTTPError as e:
        sys.exit("ComfyUI rejected the prompt: " + e.read().decode()[:3000])
    while True:
        time.sleep(2)
        hist = json.load(urllib.request.urlopen(f"{host}/history/{pid}", timeout=30))
        if pid not in hist:
            continue
        st = hist[pid].get("status", {})
        if st.get("status_str") == "error":
            sys.exit("render failed: " + json.dumps(st.get("messages"), ensure_ascii=False)[:3000])
        if st.get("completed"):
            return hist[pid]["outputs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--image", required=True)
    ap.add_argument("--direction", required=True, help="English scene / motion description")
    ap.add_argument("--soundscape", default="")
    ap.add_argument("--size", default="608x768")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=4, choices=[2, 4])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--unet", default="minimax_h3/minimax_h3_fl2va_pruned_nvfp4_all.safetensors")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--refine", action="store_true", help="SoL-Refiner 2x on this Mac")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    w, h = (int(x) for x in a.size.lower().split("x"))
    length = frames_for(a.seconds)
    text = f"integrated_multimodal_description: [Shot 1] {a.direction} There is no dialogue; no one speaks."
    if a.soundscape:
        text += f"\n\noverall_soundscape: {a.soundscape}"
    tag = uuid.uuid4().hex[:8]
    img = upload(a.host, a.image, f"f2v_{tag}{os.path.splitext(a.image)[1]}")
    t0 = time.time()
    outs = run(a.host, build_prompt(img, text, w, h, length, a.seed, a.steps, a.unet, a.tau), tag)
    wall = time.time() - t0
    v = [v for o in outs.values() for k in ("images", "videos", "gifs") for v in o.get(k, [])][0]
    q = urllib.parse.urlencode({"filename": v["filename"], "subfolder": v.get("subfolder", ""), "type": v.get("type", "output")})
    draft = a.output if not a.refine else a.output + ".draft.mp4"
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    open(draft, "wb").write(urllib.request.urlopen(f"{a.host}/view?{q}", timeout=300).read())
    res = {"path": os.path.abspath(a.output), "frames": length, "size": a.size, "steps": a.steps, "seed": a.seed, "render_s": round(wall, 1)}
    if a.refine:
        # SoL-Refiner keeps 8n+1 frames: pad by cloning the last frame, refine, trim back, put the soundtrack back
        P = length if (length - 1) % 8 == 0 else length + (8 - (length - 1) % 8)
        pad, raw = a.output + ".pad.mp4", a.output + ".raw.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", draft, "-vf", f"tpad=stop_mode=clone:stop={P - length}", "-af", "apad",
                        "-t", f"{P / FPS:.6f}", "-c:v", "libx264", "-crf", "10", "-c:a", "aac", pad], check=True)
        t1 = time.time()
        subprocess.run([os.path.expanduser("~/bin/h3refine"), "-i", pad, "-p", a.direction, "-o", raw,
                        "--width", str(w * 2), "--height", str(h * 2), "--seed", str(a.seed)], check=True, capture_output=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", raw, "-i", draft, "-map", "0:v", "-map", "1:a?", "-frames:v", str(length),
                        "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", a.output], check=True)
        res["refine_s"] = round(time.time() - t1, 1)
        for p in (pad, raw):
            os.remove(p)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
