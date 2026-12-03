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

Prints one JSON line at the end (path, engine, seconds, metrics) for tools that call it.
"""
import argparse, json, math, os, shutil, subprocess, sys, time, urllib.request
H3 = os.path.expanduser("~/h3.c")
PY = os.path.expanduser("~/.venv/bin/python")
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


def tts(text, voice, out, speed=None):
    body = {"text": text, "backend": "qwen3", "voice": voice}
    if speed: body["speed"] = speed
    req = urllib.request.Request(SIDECAR + "/tts/qwen3", data=json.dumps(body, ensure_ascii=False).encode(),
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


def refine(take, voice, prompt, out, width, height, seed):
    F = frame_count(take)
    P = F if (F - 1) % 8 == 0 else F + (8 - (F - 1) % 8)
    pad = out + ".pad.mp4"; raw = out + ".raw.mp4"
    sh(["ffmpeg", "-y", "-v", "error", "-i", take, "-vf", f"tpad=stop_mode=clone:stop={P - F}", "-af", "apad",
        "-t", f"{P / FPS:.6f}", "-c:v", "libx264", "-crf", "10", "-c:a", "aac", pad])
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
    ap.add_argument("--refine", action="store_true", help="SoL-Refiner to 2x the canvas (+~60 s)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("-o", "--output", help="output mp4 (default: WORKDIR/talk.mp4)")
    ap.add_argument("--workdir", help="default ~/h3.c/outputs/talk/<time>")
    ap.add_argument("--no-grade", action="store_true")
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
        voice = os.path.join(wd, "voice_tts.wav"); tts(a.text, a.voice, voice, a.speed)
    else:
        voice = os.path.join(wd, "voice_in.wav")
        sh(["ffmpeg", "-y", "-v", "error", "-i", os.path.expanduser(a.audio), "-ac", "1", "-ar", "24000", voice])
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
    # 3. render
    stage("render")
    for f in os.listdir(wd):
        if f.startswith("take_s") and f.endswith(".mp4"): os.remove(os.path.join(wd, f))
    log = sh(f2 + ["run", "--seeds", str(a.seed), "--engine", a.engine, "--no-resident"])
    takes = [f for f in os.listdir(wd) if f.startswith(f"take_s{a.seed}") and f.endswith(".mp4")]
    if not takes: raise SystemExit("h3talk: no take produced\n" + log[-800:])
    take = os.path.join(wd, takes[0])
    engine = "turbo" if takes[0] == f"take_s{a.seed}.mp4" else takes[0].rsplit("_", 1)[1][:-4]
    t_render = time.time() - t0
    st = json.load(open(os.path.join(wd, "flat2v.json")))
    fitted = st["voice_fitted"] if os.path.isabs(st["voice_fitted"]) else os.path.join(wd, os.path.basename(st["voice_fitted"]))
    # 4. exact voice back on, optional refine
    stage("refine" if a.refine else "mux")
    if a.refine:
        refine(take, fitted, st["prompt"], out, width, height, a.seed)
    else:
        mux(take, fitted, out, frames)
    res = {"path": out, "engine": engine, "refined": a.refine, "frames": frames, "seconds_of_video": round(frames / FPS, 2),
           "voice_seconds": round(secs, 2), "face_detected": found, "crop": box, "workdir": wd,
           "render_s": round(t_render, 1), "total_s": round(time.time() - t0, 1)}
    if not a.no_grade:
        stage("grade")
        try:
            res["grade"] = grade(out, os.path.join(wd, "ref_first.png"), fitted, frames)
        except Exception as e:
            res["grade"] = {"error": str(e)[:200]}
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
