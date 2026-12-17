#!/usr/bin/env python3
"""SoL-Refiner (NVlabs, LTX-2.5 for MiniMax-H3) as a small HTTP service on the GX10.

POST /refine?width=1152&height=1536&seed=1&prompt=<urlencoded>   body: draft mp4 (8k+1 frames, 24 fps)
  -> refined mp4 (video only; the caller muxes its own voice back)
GET  /health

Memory: the DiT's Linear weights are stored as FP8 (e4m3, per-row scale) and dequantized per layer
(~19 GB instead of 38 GB bf16). The Gemma text encoder + connectors are loaded only for a prompt that is
not in the embedding cache (~/.cache/solref/<sha>.pt) and freed right after, so the resident set is the
DiT + VAE + x2 upsampler + diffusion decoder.

Run inside ~/opt/solref/.venv with PYTHONPATH=~/opt/Sana/models/sol-refiner/MiniMax-H3.
"""
import functools, gc, hashlib, io, json, os, sys, tempfile, threading, time, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import av
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.utils import export_to_video, load_video

from sol_refiner_h3 import SoLRefinerH3Pipeline
from sol_refiner_h3.attention import LocalNattenProcessor

MODEL = os.path.expanduser(os.environ.get("SOLREF_MODEL", "~/models/sol-refiner-h3"))
CACHE = os.path.expanduser("~/.cache/solref")
PORT = int(os.environ.get("SOLREF_PORT", "8190"))
FP8 = os.environ.get("SOLREF_FP8", "1") == "1"
COMFY = os.environ.get("SOLREF_COMFY", "http://127.0.0.1:8188")
FREE_BEFORE_REFINE = os.environ.get("SOLREF_FREE_COMFY", "1") == "1"
DEV = torch.device("cuda")
LOCK = threading.Lock()


class FP8Linear(nn.Module):
    """Weight-only FP8 (e4m3, one scale per output row); dequantized to bf16 for each call."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.data.to(DEV, torch.float32)
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 448.0
        self.register_buffer("w8", (w / scale).to(torch.float8_e4m3fn))
        self.register_buffer("scale", scale.to(torch.bfloat16))
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.data.to(DEV, torch.bfloat16), requires_grad=False)
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x):
        w = self.w8.to(torch.bfloat16) * self.scale
        return F.linear(x.to(torch.bfloat16), w, self.bias)


def quantize_fp8(module: nn.Module) -> int:
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child.in_features >= 512 and child.out_features >= 512:
            setattr(module, name, FP8Linear(child)); n += 1
            del child
        else:
            n += quantize_fp8(child)
    return n


def free_comfy():
    try:
        req = urllib.request.Request(COMFY + "/free", json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                     {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
        time.sleep(2)
        log("asked ComfyUI to unload its models")
    except Exception as e:
        log("ComfyUI /free failed:", e)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_pipe():
    t = time.time()
    pipe = SoLRefinerH3Pipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                text_encoder=None, tokenizer=None, connectors=None)
    # NATTEN has no aarch64/cu130 wheel and its Flex backend recompiles per decoder tile until dynamo gives up
    # and falls back to dense attention (tens of GB). flex_na.na3d = same math, one cached BlockMask per shape.
    from flex_na import na3d
    proc = LocalNattenProcessor()
    proc._na3d = na3d
    pipe.diffusion_decoder.set_attn_processor(proc)
    tile, stride = int(os.environ.get("SOLREF_TILE", "768")), int(os.environ.get("SOLREF_STRIDE", "512"))
    pipe.diffusion_decoder.enable_tiling(
        tile_sample_min_height=tile, tile_sample_min_width=tile, tile_sample_min_num_frames=128,
        tile_sample_stride_height=stride, tile_sample_stride_width=stride, tile_sample_stride_num_frames=80)
    log(f"decoder tiles {tile}px, stride {stride}px")
    for m in (pipe.vae, pipe.latent_upsampler, pipe.diffusion_decoder):
        m.to(DEV)
    if FP8:
        tr = pipe.transformer
        # quantize layer by layer straight off the CPU copy so the bf16 DiT never sits on the GPU whole
        n = quantize_fp8(tr)
        tr.to(DEV)
        log(f"transformer: {n} Linear layers -> FP8")
    else:
        pipe.transformer.to(DEV)
    # stage timing (cuda-synchronised) in the service log
    def timed(obj, name, label):
        fn = getattr(obj, name)

        def wrapper(*a, **k):
            torch.cuda.synchronize(); t0 = time.time()
            out = fn(*a, **k)
            torch.cuda.synchronize()
            log(f"  {label}: {time.time() - t0:.1f}s, cuda peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
            return out
        setattr(obj, name, wrapper)
    timed(pipe.vae, "encode", "vae encode")
    timed(pipe.latent_upsampler, "forward", "x2 upsample")
    timed(pipe.transformer, "forward", "DiT step")
    timed(pipe.diffusion_decoder, "forward", "decoder call")
    gc.collect(); torch.cuda.empty_cache()
    log(f"pipeline ready in {time.time() - t:.1f}s, cuda allocated {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    return pipe


def prompt_embeds(pipe, prompt: str):
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha256(prompt.encode()).hexdigest()[:24]
    path = os.path.join(CACHE, key + ".pt")
    if os.path.exists(path):
        d = torch.load(path, map_location=DEV)
        return d["embeds"], d["mask"]
    t = time.time()
    # Gemma 4 12B + connectors (~30 GB bf16) only fit beside Basalt if ComfyUI lets go of its H3 models first
    free_comfy()
    full =SoLRefinerH3Pipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                vae=pipe.vae, transformer=pipe.transformer,
                                                latent_upsampler=pipe.latent_upsampler,
                                                diffusion_decoder=pipe.diffusion_decoder, scheduler=pipe.scheduler)
    full.text_encoder.to(DEV); full.connectors.to(DEV)
    with torch.no_grad():
        e, m = full._encode_text(prompt, DEV)
    torch.save({"embeds": e.cpu(), "mask": m.cpu()}, path)
    del full; gc.collect(); torch.cuda.empty_cache()
    log(f"encoded new prompt in {time.time() - t:.1f}s (cached {key})")
    return e.to(DEV), m.to(DEV)


PIPE = None


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send(200, json.dumps({"ok": PIPE is not None, "fp8": FP8,
                                        "cuda_gib": round(torch.cuda.memory_allocated() / 2**30, 1)}).encode())
        else:
            self._send(404, b"{}")

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path != "/refine":
            return self._send(404, b"{}")
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            with LOCK, tempfile.TemporaryDirectory() as td:
                src = os.path.join(td, "in.mp4"); dst = os.path.join(td, "out.mp4")
                open(src, "wb").write(data)
                with av.open(src) as s:
                    fps = float(s.streams.video[0].average_rate)
                frames = load_video(src)
                t = time.time()
                if FREE_BEFORE_REFINE:
                    free_comfy()
                emb, mask = prompt_embeds(PIPE, q.get("prompt", ""))
                t_text = time.time() - t
                res = PIPE(frames, prompt_embeds=emb, prompt_attention_mask=mask,
                           width=int(q.get("width", 1152)), height=int(q.get("height", 1536)), frame_rate=fps,
                           generator=torch.Generator("cuda").manual_seed(int(q.get("seed", 0))),
                           decoder_generator=torch.Generator("cuda").manual_seed(int(q.get("decoder_seed", 20260826)))
                           ).frames[0]
                export_to_video(res, dst, fps=fps, macro_block_size=1)
                body = open(dst, "rb").read()
                log(f"refined {len(frames)} frames -> {q.get('width')}x{q.get('height')} in {time.time() - t:.1f}s "
                    f"(text {t_text:.1f}s), peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
                import flex_na
                flex_na.clear()
                torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
            self._send(200, body, "video/mp4")
        except Exception as e:
            import traceback; traceback.print_exc()
            self._send(500, json.dumps({"error": str(e)[:2000]}).encode())


if __name__ == "__main__":
    PIPE = load_pipe()
    log(f"listening on :{PORT}")
    # one request at a time in the main thread (torch.compile / dynamo state is happiest there)
    HTTPServer(("0.0.0.0", PORT), H).serve_forever()
