#!/usr/bin/env python3
"""h3talk -- a talking-head video from a face picture and a voice, in one command.

    h3talk -i face.png -t "大家好，今天..." -v Kaede -o out.mp4          # QwenTTS voice from text
    h3talk -i face.png -a line.wav --line "大家好，今天..." -o out.mp4    # your own recording / TTS file
    h3talk ... --refine                                                 # + SoL-Refiner to 2x (768x1024)
    h3talk ... --last end.png | --pin-last                              # pin the last frame too

Pipeline (each step is the measured choice, see FLAT2V.md and outputs/pih3/):
  1. voice: -a file, or -t text through the QwenTTS sidecar (127.0.0.1:8870 /tts/qwen3, registered voice -v)
  2. frames: the voice length rounded UP to a legal 5+17k count, so the line is never cut (flat2v alone rounds down)
  3. crop: a 3:4 head-and-shoulders box around the detected face (or --crop x,y,w,h); canvas 384x512 by default
  4. FLAT2V: audio-anchored FL2VA; engine auto = pi-H3 1.5 2-step DWD with one reference (35-40% faster than turbo,
     wider mouth), turbo 3-step when the last frame is pinned too
  5. the exact voice is put back on the picture (mono), so the soundtrack is the file, not its VAE round trip
  6. --refine: SoL-Refiner (h3refine) at 2x. It keeps 8n+1 frames and cuts the audio with them, so the take is padded
     by cloning its last frame, refined, trimmed back and re-muxed; mouth correlation with the draft 0.93-0.97
  7. grade: take_report aperture / head / audio (and a verdict)
  1b. lead: 0.3 s of silence before the voice (--lead). Frame 0 is the pinned still with the mouth shut; a voice that
     starts at frame 0 left the whole take late (11.5 s line, 3 seeds: global lag 6/6/10 -> 2/1/3 frames with the lead)
  8. sync: the mouth can trail the voice by 1-10 frames (per seed, and again after refine); tools/avsync.py finds
     the face that talks, measures the lag and delays the voice by it (--no-sync to skip)

Prints one JSON line at the end (path, engine, seconds, metrics) for tools that call it.
"""
import argparse, json, math, os, shutil, subprocess, sys, time, urllib.request
H3 = os.path.expanduser("~/h3.c")
PY = os.path.expanduser("~/.venv/bin/python")
SOLREF = os.environ.get("H3_SOLREF", "http://100.71.210.79:8190")
SIDECAR = os.environ.get("KAEDECODE_ASR_URL", "http://127.0.0.1:8870").rstrip("/")
FPS = 24
os.environ["PATH"] = "/opt/homebrew/bin:" + os.environ.get("PATH", "/usr/bin:/bin")


def stage(name):
    """One line per pipeline step on stderr, for front ends (the QwenTTS app) to show progress."""
    print(f"h3talk: stage {name}", file=sys.stderr, flush=True)


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        sys.stderr.write((r.stdout or "")[-1500:] + (r.stderr or "")[-1500:])
        raise SystemExit(f"h3talk: failed: {' '.join(map(str, cmd[:4]))} ...")
    return r.stdout


def duration(p):
    return float(sh(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p]).strip())


def frame_count(p):
    return int(sh(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                   "stream=nb_read_frames", "-of", "csv=p=0", p]).strip())


def tts(text, voice, out, speed=None, route="qwen3"):
    body = {"text": text, "voice": voice}
    if route == "qwen3": body["backend"] = "qwen3"
    if speed: body["speed"] = speed
    req = urllib.request.Request(SIDECAR + ("/tts/qwen3" if route == "qwen3" else "/tts"), data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        audio = urllib.request.urlopen(req, timeout=1800).read()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"h3talk: TTS failed: {e.read()[:300]!r}")
    mp3 = out + ".mp3"
    open(mp3, "wb").write(audio)
    sh(["ffmpeg", "-y", "-v", "error", "-i", mp3, "-ac", "1", "-ar", "24000", out])


def legal_frames_up(seconds):
    # h3 refuses a reference voice under 2 s: 56 frames (2.33 s) is the shortest legal take that clears it,
    # so a short line is padded with silence instead of failing
    n = math.ceil(seconds * FPS)
    return max(56, 5 + max(1, math.ceil((n - 5) / 17)) * 17)


def face_box(path, width, height):
    """Largest sensible 3:4 head-and-shoulders box: face height ~38% of the box, eyes in the upper half."""
    import cv2
    img = cv2.imread(path)
    H, W = img.shape[:2]
    aspect = width / height
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = det.detectMultiScale(g, 1.1, 5, minSize=(max(40, W // 20),) * 2)
    if len(faces):
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        bh = min(H, int(h / 0.38)); bw = int(round(bh * aspect))
        if bw > W: bw = W; bh = int(round(bw / aspect))
        cx, cy = x + w / 2, y + h * 0.55
        bx = int(round(min(max(cx - bw / 2, 0), W - bw))); by = int(round(min(max(cy - bh * 0.42, 0), H - bh)))
    else:
        bh = H; bw = int(round(bh * aspect))
        if bw > W: bw = W; bh = int(round(bw / aspect))
        bx, by = (W - bw) // 2, (H - bh) // 2
    # exact aspect: flat2v refuses a box that would be squashed
    bw = int(round(bh * aspect)) if abs(bw / bh - aspect) > 1e-6 else bw
    while abs(bw / bh - aspect) > 1e-6:
        bh -= 1; bw = round(bh * aspect)
    return bx, by, bw, bh, len(faces) > 0


def refine(take, voice, prompt, out, width, height, seed, remote=False):
    F = frame_count(take)
    P = F if (F - 1) % 8 == 0 else F + (8 - (F - 1) % 8)
    pad = out + ".pad.mp4"; raw = out + ".raw.mp4"
    sh(["ffmpeg", "-y", "-v", "error", "-i", take, "-vf", f"tpad=stop_mode=clone:stop={P - F}", "-af", "apad",
        "-t", f"{P / FPS:.6f}", "-c:v", "libx264", "-crf", "10", "-c:a", "aac", pad])
    if remote:
        # SoL-Refiner on the GX10 (gx10/solref_server.py): same pad -> refine -> mux, the DiT runs there
        import urllib.parse, urllib.request
        q = urllib.parse.urlencode({"width": width * 2, "height": height * 2, "seed": seed, "prompt": prompt})
        req = urllib.request.Request(f"{SOLREF}/refine?{q}", open(pad, "rb").read(), {"Content-Type": "video/mp4"})
        with open(raw, "wb") as f:
            f.write(urllib.request.urlopen(req, timeout=1800).read())
    else:
        sh([os.path.expanduser("~/bin/h3refine"), "-i", pad, "-p", prompt, "-o", raw,
            "--width", str(width * 2), "--height", str(height * 2), "--seed", str(seed)])
    mux(raw, voice, out, F)
    for p in (pad, raw): os.remove(p)


def mux(video, voice, out, frames):
    sh(["ffmpeg", "-y", "-v", "error", "-i", video, "-i", voice, "-map", "0:v", "-map", "1:a",
        "-frames:v", str(frames), "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ac", "1", out])


def grade(path, ref, voice, frames):
    sys.path.insert(0, os.path.join(H3, "tools"))
    import numpy as np
    from PIL import Image
    from take_report import report, verdict, _audio
    small = path
    w, h = Image.open(ref).size
    if json.loads(sh(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width",
                      "-of", "json", path]))["streams"][0]["width"] != w:
        small = path + ".grade.mp4"
        sh(["ffmpeg", "-y", "-v", "error", "-i", path, "-vf", f"scale={w}:{h}:flags=area", "-c:v", "libx264",
            "-crf", "12", "-c:a", "copy", small])
    m = report(small, last=frames - 1, ref=np.asarray(Image.open(ref).convert("RGB")).astype(np.float32),
               src=_audio(voice))
    v = verdict(m)
    if small != path: os.remove(small)
    return {k: round(m[k], 4) for k in ("aperture", "head", "anchor0", "audio_r")} | {"verdict": v}


def ig_version(path):
    """Instagram cut: keep the top 85.9% (FLAT2V can burn captions into the bottom band), 4:5, 1080x1350, light
    temporal grain so it does not look like a clean render. Same recipe the persona SOP settled on (D mode)."""
    w, h = (int(x) for x in sh(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                                "stream=width,height", "-of", "csv=p=0", path]).strip().split(","))
    cw, ch = int(w * 0.9167) // 2 * 2, int(h * 0.859) // 2 * 2
    dst = path[:-4] + "_ig.mp4"
    sh(["ffmpeg", "-y", "-v", "error", "-i", path, "-vf",
        f"crop={cw}:{ch}:{(w - cw) // 2}:0,scale=1080:1350:flags=lanczos,noise=c0s=4:allf=t",
        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", dst])
    return dst


# 2026-12-04: review moved from occamy (omlx.cto.tw) to Qwen4-35B-A3B zhTW on the M5 oMLX -- same answers on the
# caption / mouth-covered / logo / phone checks, 5-10x faster. The output key stays "occamy" for existing logs.
OCCAMY = (os.environ.get("TALK_REVIEW_URL", "http://127.0.0.1:8000/v1/chat/completions"), "hihi",
          os.environ.get("TALK_REVIEW_MODEL", "Qwen4-35B-A3B-Uncensored-oQ4e-mtp-zhTW"))
REVIEW_FALLBACK = ("https://omlx.cto.tw/v1/chat/completions", "hihi", "occamy-1.0-abliterated-mtp-mlx-4bit-zhTW")
REVIEW_Q = ("這是同一支影片每1/3秒截的畫面。1)任何一格有沒有文字或字幕？2)每一格都是同一個人嗎？"
            "3)有沒有哪一格嘴巴被手或物品遮住？4)有沒有眼鏡？5)表情是什麼情緒？簡短逐項回答。")


def review(path, base=None):
    """Frame grid every 1/3 s, occamy's read of it, and what ASR hears -- for a human to pick a take."""
    import base64, glob, tempfile
    from PIL import Image
    d = tempfile.mkdtemp()
    sh(["ffmpeg", "-v", "error", "-i", path, "-vf", "fps=3,scale=200:-1", d + "/%03d.jpg"])
    ims = [Image.open(f) for f in sorted(glob.glob(d + "/*.jpg"))]
    iw, ih = ims[0].size; c = 8
    S = Image.new("RGB", (iw * c, ih * ((len(ims) + c - 1) // c)))
    for k, im in enumerate(ims): S.paste(im, ((k % c) * iw, (k // c) * ih))
    grid = (base or path)[:-4] + "_grid.jpg"; S.save(grid, quality=85)
    shutil.rmtree(d, ignore_errors=True)
    out = {"grid": grid}
    try:
        b = base64.b64encode(open(grid, "rb").read()).decode()
        body = {"model": OCCAMY[2], "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}}, {"type": "text", "text": REVIEW_Q}]}]}
        last = None
        for url, key, model in (OCCAMY, REVIEW_FALLBACK):   # Qwen4 unreachable -> only the M3 occamy, never the M5 copy
            try:
                req = urllib.request.Request(url, json.dumps(dict(body, model=model)).encode(),
                                             {"Content-Type": "application/json", "Authorization": "Bearer " + key})
                out["occamy"] = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"]
                out["review_model"] = model
                break
            except Exception as e:
                last = e
        else:
            out["occamy"] = f"(review failed: {last})"
    except Exception as e:
        out["occamy"] = f"(review failed: {e})"
    try:
        wav = path[:-4] + "_asr.wav"
        sh(["ffmpeg", "-y", "-v", "error", "-i", path, "-ar", "16000", "-ac", "1", wav])
        r = subprocess.run(["curl", "-s", "-m", "120", SIDECAR + "/transcribe", "-F", f"audio=@{wav}", "-F", "language=zh"],
                           capture_output=True, text=True)
        out["asr"] = json.loads(r.stdout).get("text", "")
        os.remove(wav)
    except Exception as e:
        out["asr"] = f"(asr failed: {e})"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--image", required=True, help="face picture (the character reference)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("-a", "--audio", help="voice file (wav/mp3/m4a)")
    g.add_argument("-t", "--text", help="line to speak with QwenTTS (needs -v)")
    ap.add_argument("-v", "--voice", help="registered QwenTTS voice id (GET :8870/voices), e.g. Kaede, taoge")
    ap.add_argument("--speed", type=float)
    ap.add_argument("--line", help="what is said (defaults to --text); helps expression")
    ap.add_argument("--direction", default=None, help="English scene description (not read aloud)")
    ap.add_argument("--last", help="picture for the last frame (pins both ends -> turbo)")
    ap.add_argument("--pin-last", action="store_true", help="pin the last frame to the same crop")
    ap.add_argument("--crop", help="x,y,w,h box in the picture (3:4); default: around the detected face")
    ap.add_argument("--size", default="384x512", help="canvas WxH (3:4 head crop; 384x512 is the floor)")
    ap.add_argument("--engine", default="auto", choices=("auto", "pi2", "pi4", "turbo"))
    ap.add_argument("--backend", default="mac", choices=("mac", "comfy"),
                    help="mac: h3.c on this Mac; comfy: ComfyUI on the GX10 (tools/comfy_flat2v.py, H3_COMFY host), pi-H3 + audio lock")
    ap.add_argument("--speaker", default="The speaker", help="comfy backend: who says the line in the prompt")
    ap.add_argument("--refine", action="store_true", help="SoL-Refiner to 2x the canvas (+~60 s)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, nargs="+", help="several takes (one per seed) from one setup; outputs NAME_sSEED.mp4")
    ap.add_argument("--tts-route", default="qwen3", choices=("qwen3", "tts"),
                    help="sidecar endpoint for -t: /tts/qwen3 (default) or /tts (the sidecar's own router)")
    ap.add_argument("--ig", action="store_true",
                    help="also write NAME_ig.mp4 for Instagram: drop the bottom band where FLAT2V can burn captions, "
                         "4:5 1080x1350, light grain (only for takes that pass the grade)")
    ap.add_argument("--review", action="store_true",
                    help="frame grid every 1/3 s + occamy (captions / same person / mouth covered / glasses / mood) + ASR")
    ap.add_argument("--log", help="append one JSON record per take to this jsonl (status 待人工挑選)")
    ap.add_argument("-o", "--output", help="output mp4 (default: WORKDIR/talk.mp4)")
    ap.add_argument("--workdir", help="default ~/h3.c/outputs/talk/<time>")
    ap.add_argument("--no-grade", action="store_true")
    ap.add_argument("--no-sync", action="store_true", help="keep the voice where it is (no mouth-lag measurement)")
    ap.add_argument("--lead", type=float, default=0.3, help="seconds of silence before the voice: frame 0 is the shut-mouth still, a voice at frame 0 makes the whole take run late (0 to turn off)")
    a = ap.parse_args()
    if a.text and not a.voice:
        raise SystemExit("h3talk: -t needs -v VOICE (a registered QwenTTS voice)")
    t0 = time.time()
    width, height = (int(x) for x in a.size.lower().split("x"))
    wd = os.path.abspath(os.path.expanduser(a.workdir or os.path.join(H3, "outputs/talk", time.strftime("%y%m%d-%H%M%S"))))
    os.makedirs(wd, exist_ok=True)
    out = os.path.abspath(os.path.expanduser(a.output or os.path.join(wd, "talk.mp4")))
    image = os.path.abspath(os.path.expanduser(a.image))
    # 1. voice
    stage("voice")
    if a.text:
        voice = os.path.join(wd, "voice_tts.wav"); tts(a.text, a.voice, voice, a.speed, a.tts_route)
    else:
        voice = os.path.join(wd, "voice_in.wav")
        sh(["ffmpeg", "-y", "-v", "error", "-i", os.path.expanduser(a.audio), "-ac", "1", "-ar", "24000", voice])
    if a.lead > 0:
        # frame 0 is the pinned still with the mouth shut: a voice that starts at frame 0 cannot be met on time
        led = voice[:-4] + "_lead.wav"
        sh(["ffmpeg", "-y", "-v", "error", "-i", voice, "-af", f"adelay={int(round(a.lead * 1000))}:all=1",
            "-ac", "1", "-ar", "24000", led])
        voice = led
    secs = duration(voice)
    frames = legal_frames_up(secs)
    # 2. state via flat2v
    f2 = [PY, os.path.join(H3, "tools/flat2v.py"), wd]
    init = f2 + ["init", "--poster", image, "--voice", voice, "--frames", str(frames),
                 "--width", str(width), "--height", str(height)]
    line = a.line or a.text
    if line: init += ["--line", line]
    if a.direction: init += ["--direction", a.direction]
    if os.path.exists(os.path.join(wd, "flat2v.json")): os.remove(os.path.join(wd, "flat2v.json"))
    sh(init)
    if a.crop:
        box = a.crop; found = True
    else:
        bx, by, bw, bh, found = face_box(image, width, height); box = f"{bx},{by},{bw},{bh}"
    crops = f2 + ["crops", "--first", box]
    if a.last or a.pin_last: crops += ["--last", box]
    sh(crops)
    if a.last:
        lb = a.crop or ",".join(map(str, face_box(os.path.expanduser(a.last), width, height)[:4]))
        sys.path.insert(0, os.path.join(H3, "tools"))
        from flat2v import make_crop
        make_crop(os.path.expanduser(a.last), [int(x) for x in lb.split(",")], width, height,
                  os.path.join(wd, "ref_last.png"))
    # 3. render, one take per seed
    seeds = a.seeds or [a.seed]
    st = json.load(open(os.path.join(wd, "flat2v.json")))
    fitted = st["voice_fitted"] if os.path.isabs(st["voice_fitted"]) else os.path.join(wd, os.path.basename(st["voice_fitted"]))
    stem = out[:-4] if out.endswith(".mp4") else out
    mem = ""
    try:
        mem = sh(["memory_pressure"]).strip().splitlines()[-1]
    except SystemExit:
        pass
    takes_out = []
    for seed in seeds:
        t1 = time.time()
        dst = out if len(seeds) == 1 else f"{stem}_s{seed}.mp4"
        stage("render")
        for f in os.listdir(wd):
            if f.startswith(f"take_s{seed}") and f.endswith(".mp4"): os.remove(os.path.join(wd, f))
        try:
            if a.backend == "comfy":
                cmd = [PY, os.path.join(H3, "tools/comfy_flat2v.py"), "-i", os.path.join(wd, "ref_first.png"),
                       "-a", fitted, "--line", line or "", "--direction", a.direction or "", "--speaker", a.speaker,
                       "--size", f"{width}x{height}", "--frames", str(frames), "--seed", str(seed),
                       "--steps", "4" if a.engine == "pi4" else "2", "-o", os.path.join(wd, f"take_s{seed}_comfy.mp4")]
                log = sh(cmd)
            else:
                log = sh(f2 + ["run", "--seeds", str(seed), "--engine", a.engine, "--no-resident"])
        except SystemExit as e:
            if len(seeds) == 1: raise
            takes_out.append({"seed": seed, "error": str(e)}); continue
        takes = [f for f in os.listdir(wd) if f.startswith(f"take_s{seed}") and f.endswith(".mp4")]
        if not takes: raise SystemExit("h3talk: no take produced\n" + log[-800:])
        take = os.path.join(wd, takes[0])
        engine = "turbo" if takes[0] == f"take_s{seed}.mp4" else takes[0].rsplit("_", 1)[1][:-4]
        t_render = time.time() - t1
        # 4. exact voice back on, optional refine
        stage("refine" if a.refine else "mux")
        if a.refine:
            refine(take, fitted, st["prompt"], dst, width, height, seed, remote=os.environ.get("H3_REFINE") == "gx10")
        else:
            mux(take, fitted, dst, frames)
        res = {"path": dst, "seed": seed, "engine": engine, "refined": a.refine, "frames": frames,
               "seconds_of_video": round(frames / FPS, 2), "voice_seconds": round(secs, 2), "face_detected": found,
               "crop": box, "workdir": wd, "render_s": round(t_render, 1)}
        passed = True
        if not a.no_grade:
            stage("grade")
            try:
                res["grade"] = grade(dst, os.path.join(wd, "ref_first.png"), fitted, frames)
                passed = res["grade"]["aperture"] >= 0.088 and res["grade"]["head"] >= 2.5
            except Exception as e:
                res["grade"] = {"error": str(e)[:200]}
            res["pass_grade"] = passed
        if not a.no_sync:
            # the generated mouth can trail the anchored voice by 1-10 frames, different per seed and again after
            # refine; measure the speaking face on this take and delay the voice to match (tools/avsync.py)
            stage("sync")
            try:
                sys.path.insert(0, os.path.join(H3, "tools"))
                import avsync
                res["sync"] = avsync.fix(dst)
            except Exception as e:
                res["sync"] = {"error": str(e)[:200]}
        if a.ig and passed:
            stage("ig")
            res["ig"] = ig_version(dst)
        if a.review:
            stage("review")
            res.update(review(res.get("ig") or dst, base=dst))
        res["total_s"] = round(time.time() - t1, 1)
        if a.log:
            rec = {"date": time.strftime("%Y-%m-%d %H:%M"), "name": os.path.basename(stem), "photo": image, "crop": box,
                   "line": line, "voice": a.voice or os.path.basename(a.audio or ""), "direction": a.direction,
                   "method": f"h3talk {engine}" + (" refine" if a.refine else "") + (" ig" if a.ig else ""),
                   "mem": mem, **res, "status": "待人工挑選"}
            with open(os.path.expanduser(a.log), "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        takes_out.append(res)
        if len(seeds) > 1:
            print(json.dumps(res, ensure_ascii=False), flush=True)
    if len(seeds) == 1:
        takes_out[0]["total_s"] = round(time.time() - t0, 1)
        print(json.dumps(takes_out[0], ensure_ascii=False))
    else:
        print(json.dumps({"takes": takes_out, "passed": [t["path"] for t in takes_out if t.get("pass_grade")],
                          "total_s": round(time.time() - t0, 1)}, ensure_ascii=False))

if __name__ == "__main__":
    main()
