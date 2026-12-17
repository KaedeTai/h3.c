#!/usr/bin/env python3
"""FLAT2V on a remote ComfyUI (GX10 / GB10): MiniMax H3 FL2VA + first-frame pin + audio lock + pi-H3.

Sends a first frame and a voice track to ComfyUI, renders with the source audio frozen in the
AV latent (comfyui-h3-audio-drive-auto, mode=lock_source) and pi-H3 1.5 (2 or 4 steps),
and downloads the finished mp4.

  comfy_flat2v.py -i first.png -a voice.wav --line "幹！我他媽的也太帥了！" \
      --direction "Night street ..." --size 576x768 --seed 2 -o out.mp4

Needs on the server: ComfyUI >= 0.48 with ComfyUI-piFlow and comfyui-h3-audio-drive-auto,
models/diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_nvfp4_all.safetensors (or --unet),
the Comfy-Org H3 text encoder / video VAE / audio VAE, and models/loras/pi_h3_1_5_{2,4}step_adapter.safetensors.
"""
import argparse, json, math, os, sys, time, uuid, urllib.parse, urllib.request
import wave

DEFAULT_HOST = os.environ.get("H3_COMFY", "http://100.71.210.79:8188")


def frames_for(seconds, fps=24):
    n = max(5, round(seconds * fps))
    return n + (5 - n % 17) % 17          # H3 grid: 17k + 5


def wav_seconds(path):
    try:
        with wave.open(path) as w:
            return w.getnframes() / float(w.getframerate())
    except wave.Error:
        import soundfile as sf
        info = sf.info(path)
        return info.frames / float(info.samplerate)


def upload(host, path, name):
    boundary = uuid.uuid4().hex
    data = open(path, "rb").read()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + data + \
           f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(host + "/upload/image", body,
                                 {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req, timeout=120))["name"]


def build_prompt(img, aud, text, w, h, length, seed, steps, unet, tau, offset):
    adapter = f"pi_h3_1_5_{steps}step_adapter.safetensors"
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "Load LakonLab Adapter", "inputs": {"model": ["1", 0], "adapter_name": adapter, "adapter_strength": 1.0}},
        "3": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["2", 0], "shift_video": 12.0, "shift_audio": 3.0}},
        "4": {"class_type": "BlockSparseAttention", "inputs": {
            "model": ["3", 0], "selection": "sol-attn", "selection.tau": tau, "start_percent": 0.0,
            "end_percent": 1.0, "dense_blocks": "0, 1", "min_tokens": 12288, "extra_tokens": 0,
            "sink_conditioning": "exact_kv_and_rows", "verbose": False}},
        "5": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax"}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "8": {"class_type": "LoadImage", "inputs": {"image": img}},
        "9": {"class_type": "LoadAudio", "inputs": {"audio": aud}},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["5", 0], "vae": ["6", 0], "prompt": text, "width": w, "height": h,
            "length": length, "first_frame": ["8", 0]}},
        "11": {"class_type": "H3AudioDriveAuto", "inputs": {
            "audio": ["9", 0], "audio_vae": ["7", 0], "mode": "lock_source", "remix_strength": 0.35,
            "pad_mode": "silence", "width": w, "height": h, "max_window_seconds": 14.0,
            "window_overlap_seconds": 0.5, "audio_offset_frames": offset, "av_latent": ["10", 1]}},
        "12": {"class_type": "pi-Flow Scheduler", "inputs": {"model": ["4", 0], "steps": steps, "min_raw_t": 0.0,
                                                           "max_raw_t": 1.0, "final_step_size_scale": 0.5}},
        "13": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "14": {"class_type": "BasicGuider", "inputs": {"model": ["4", 0], "conditioning": ["10", 0]}},
        "15": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "16": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["15", 0], "guider": ["14", 0], "sampler": ["13", 0], "sigmas": ["12", 0], "latent_image": ["11", 0]}},
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["6", 0]}},
        "18": {"class_type": "CreateVideo", "inputs": {"images": ["17", 0], "fps": 24.0, "audio": ["11", 1]}},
        "19": {"class_type": "SaveVideo", "inputs": {"video": ["18", 0], "filename_prefix": "flat2v/take",
                                                    "format": "mp4", "format.codec": "h264"}},
    }
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-i", "--image", required=True, help="first frame (already cropped to --size)")
    ap.add_argument("-a", "--audio", required=True, help="voice wav (with its lead silence)")
    ap.add_argument("--line", required=True, help="spoken line (goes in <d>[Chinese] ...</d>)")
    ap.add_argument("--direction", default="", help="scene / performance description")
    ap.add_argument("--speaker", default="The man", help="who speaks, e.g. 'The man on the right'")
    ap.add_argument("--soundscape", default="", help="ambient sound description")
    ap.add_argument("--lang", default="Chinese")
    ap.add_argument("--size", default="576x768")
    ap.add_argument("--frames", type=int, default=0, help="default: voice length on the 17k+5 grid")
    ap.add_argument("--steps", type=int, default=2, choices=[2, 4])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tau", type=float, default=1.0, help="Sol-Attn sparsity (higher = sparser/faster)")
    ap.add_argument("--offset", type=int, default=0, help="audio_offset_frames for the muxed track")
    ap.add_argument("--unet", default="minimax_h3/minimax_h3_fl2va_pruned_nvfp4_all.safetensors")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--dump", action="store_true", help="print the API prompt and exit")
    a = ap.parse_args()

    w, h = (int(x) for x in a.size.lower().split("x"))
    length = a.frames or frames_for(wav_seconds(a.audio))
    text = (f"integrated_multimodal_description: [Shot 1] {a.direction} "
            f"{a.speaker} (S1) says: <d>[{a.lang}] {a.line}</d>")
    if a.soundscape:
        text += f"\n\noverall_soundscape: {a.soundscape}"

    tag = uuid.uuid4().hex[:8]
    if a.dump:
        print(json.dumps(build_prompt("first.png", "voice.wav", text, w, h, length, a.seed, a.steps,
                                      a.unet, a.tau, a.offset), ensure_ascii=False, indent=1))
        return
    img = upload(a.host, a.image, f"flat2v_{tag}{os.path.splitext(a.image)[1]}")
    aud = upload(a.host, a.audio, f"flat2v_{tag}{os.path.splitext(a.audio)[1]}")
    g = build_prompt(img, aud, text, w, h, length, a.seed, a.steps, a.unet, a.tau, a.offset)

    t0 = time.time()
    req = urllib.request.Request(a.host + "/prompt", json.dumps({"prompt": g, "client_id": tag}).encode(),
                                 {"Content-Type": "application/json"})
    try:
        pid = json.load(urllib.request.urlopen(req, timeout=60))["prompt_id"]
    except urllib.error.HTTPError as e:
        sys.exit("ComfyUI rejected the prompt: " + e.read().decode()[:3000])
    while True:
        time.sleep(2)
        hist = json.load(urllib.request.urlopen(f"{a.host}/history/{pid}", timeout=30))
        if pid not in hist:
            continue
        st = hist[pid].get("status", {})
        if st.get("status_str") == "error" or (st.get("completed") is False and st.get("messages") and
                                               any(m[0] == "execution_error" for m in st["messages"])):
            sys.exit("render failed: " + json.dumps(st.get("messages"), ensure_ascii=False)[:3000])
        if st.get("completed"):
            break
    wall = time.time() - t0
    outs = hist[pid]["outputs"]
    vids = [v for o in outs.values() for k in ("images", "videos", "gifs") for v in o.get(k, [])]
    if not vids:
        sys.exit("no video in outputs: " + json.dumps(outs)[:1000])
    v = vids[0]
    q = urllib.parse.urlencode({"filename": v["filename"], "subfolder": v.get("subfolder", ""), "type": v.get("type", "output")})
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "wb") as f:
        f.write(urllib.request.urlopen(f"{a.host}/view?{q}", timeout=300).read())
    print(json.dumps({"path": os.path.abspath(a.output), "frames": length, "size": a.size, "steps": a.steps,
                      "seed": a.seed, "render_s": round(wall, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
