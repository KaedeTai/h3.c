#!/usr/bin/env python3
"""avsync -- measure how far the speaker's mouth trails the soundtrack, and fix it by delaying the audio.

    avsync.py take.mp4                 # report only: speaker face, lag (frames, sub-frame), r
    avsync.py take.mp4 -o fixed.mp4    # delay the voice by the lag, clone the last frame to keep the tail

Why this exists (2026-12-10, h3talk on a two-person photo): the soundtrack h3 writes is the anchored voice to the
millisecond -- decoded audio vs voice_fitted.wav cross-correlate at 0 ms on all 72 takes checked -- so the remux is
not the problem. It is the picture: on some setups the generated mouth runs 1-10 frames behind the voice, and the
amount differs per seed and changes again under SoL-Refiner. A constant offset cannot fix that, so every take is
measured and corrected on its own.

Speaker: every face mediapipe finds (up to 4) is tracked by its centre; the one whose lip aperture moves most is
the one talking, so a silent second person in frame is ignored.

Lag: aperture vs the voice's RMS per video frame, z-scored, best Pearson r over -12..+15 frames with a parabolic
sub-frame peak. Positive = mouth after voice. Only corrected when it is clearly better than leaving it alone:
lag >= 1 frame, r_best >= 0.25 and r_best - r(0) >= 0.04 -- otherwise the take is left untouched. A correction is
kept only if the corrected take then measures within 2 frames of 0 or at least halves the lag (a one-word
clip once went 9 -> 15; a 14-frame take went to 6.5 and is kept).
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, wave
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lipsync_score as L
import cv2, mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

FPS = 24.0
LO, HI = -12, 15
MIN_R, MIN_GAIN = 0.25, 0.04
MAX_AFTER = 2.0   # frames: a correction is undone unless it lands within this, or at least halves the lag


def _mesh(n):
    L._landmarker()  # raises with the download hint if the model is missing
    return mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=L.MODEL),
        running_mode=mp_vision.RunningMode.IMAGE, num_faces=n))


def speaker_mouth(mp4, max_faces=4):
    """Aperture curve of the face that talks: faces tracked by centre, the most articulating one wins."""
    d = tempfile.mkdtemp()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp4, *L._fps_mode_flag(), f"{d}/f_%05d.png"], check=True)
    mesh = _mesh(max_faces)
    tracks = []   # each: {"c": last centre (x, y), "v": {frame: aperture}}
    files = sorted(os.listdir(d))
    for i, fn in enumerate(files):
        img = cv2.cvtColor(cv2.imread(f"{d}/{fn}"), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        res = mesh.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
        for lm in res.face_landmarks or []:
            xs = np.array([p.x for p in lm]) * w; ys = np.array([p.y for p in lm]) * h
            c = np.array([xs.mean(), ys.mean()]); fw = xs.max() - xs.min()
            p = lambda k: np.array([lm[k].x * w, lm[k].y * h])
            ap = float(np.linalg.norm(p(L.UPPER) - p(L.LOWER)) / (np.linalg.norm(p(L.LEFT) - p(L.RIGHT)) + 1e-6))
            best = min(tracks, key=lambda t: np.linalg.norm(t["c"] - c), default=None)
            if best is not None and np.linalg.norm(best["c"] - c) < 0.6 * fw and i not in best["v"]:
                best["c"] = c; best["v"][i] = ap
            else:
                tracks.append({"c": c, "v": {i: ap}})
    mesh.close(); shutil.rmtree(d, ignore_errors=True)
    n = len(files)
    good = [t for t in tracks if len(t["v"]) >= 0.6 * n]
    if not good: return None, 0
    curves = []
    for t in good:
        v = np.full(n, np.nan)
        for k, a in t["v"].items(): v[k] = a
        idx = np.arange(n); ok = ~np.isnan(v)
        curves.append(np.interp(idx, idx[ok], v[ok]))
    k = int(np.argmax([np.std(c) for c in curves]))
    return curves[k], len(good)


def voice_env(mp4, n):
    t = tempfile.mktemp(suffix=".wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", t], check=True)
    with wave.open(t) as f:
        y = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(float); sr = f.getframerate()
    os.unlink(t)
    hop = sr / FPS
    return np.array([np.sqrt((y[int(i * hop):int((i + 1) * hop)] ** 2).mean() + 1e-9) for i in range(n)])


def lag_curve(m, s):
    out = {}
    for lag in range(LO, HI + 1):
        a = m[max(0, lag):len(m) + min(0, lag)]; c = s[max(0, -lag):len(s) - max(0, lag)]
        n = min(len(a), len(c))
        if n >= 20: out[lag] = float(np.dot(L.z(a[:n]), L.z(c[:n])) / n)
    return out


def measure(mp4):
    m, faces = speaker_mouth(mp4)
    if m is None: return {"faces": 0, "lag": 0.0, "r": None, "r0": None, "fix": False}
    c = lag_curve(m, voice_env(mp4, len(m)))
    k = max(c, key=c.get); frac = float(k)
    if k - 1 in c and k + 1 in c:
        y0, y1, y2 = c[k - 1], c[k], c[k + 1]; dd = y0 - 2 * y1 + y2
        if dd < 0: frac = k + 0.5 * (y0 - y2) / dd
    fix = k >= 1 and c[k] >= MIN_R and c[k] - c.get(0, -1) >= MIN_GAIN
    return {"faces": faces, "lag": round(frac, 2), "lag_frames": k, "r": round(c[k], 3),
            "r0": round(c.get(0, float("nan")), 3), "fix": bool(fix)}


def delay_audio(src, dst, lag_frames):
    """Voice later by lag. The take normally ends in silence (the voice is padded up to a legal frame count), so the
    shift is absorbed by that tail and the picture keeps its length; only if the voice would run past the last frame
    is the last frame cloned -- a frozen tail stops the rain, so it is the last resort, and as short as possible."""
    ms = int(round(lag_frames / FPS * 1000))
    n = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_frames", "-of", "csv=p=0", src], capture_output=True, text=True).stdout.strip())
    env = voice_env(src, n)
    voiced = np.nonzero(env > 0.05 * env.max())[0]
    last = int(voiced[-1]) if len(voiced) else 0
    pad = max(0, int(np.ceil(last + 1 + lag_frames + 1 - n)))
    vf = f"[0:v]tpad=stop_mode=clone:stop={pad}[v];" if pad else "[0:v]null[v];"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-filter_complex",
                    vf + f"[0:a]adelay={ms}:all=1,apad,atrim=0:{(n + pad) / FPS:.6f}[a]",
                    "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "14",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ac", "1", dst], check=True)


def fix(src, dst=None):
    """Measure; if worth it, write the corrected take (to dst, or in place). Returns the report."""
    rep = measure(src)
    if rep["fix"]:
        tmp = (dst or src) + ".sync.mp4"
        delay_audio(src, tmp, rep["lag"])
        after = measure(tmp)
        rep["after"] = {"lag": after["lag"], "r": after["r"]}
        # short clips (a word or two) can fool the measurement: keep the shift only if the result reads in sync
        if abs(after["lag"]) <= MAX_AFTER or abs(after["lag"]) < 0.5 * abs(rep["lag"]):
            os.replace(tmp, dst or src)
        else:
            os.remove(tmp); rep["fix"] = False; rep["reverted"] = True
            if dst and dst != src: shutil.copyfile(src, dst)
    elif dst and dst != src:
        shutil.copyfile(src, dst)
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video"); ap.add_argument("-o", "--output")
    a = ap.parse_args()
    print(json.dumps(fix(a.video, a.output) if a.output else measure(a.video), ensure_ascii=False))
