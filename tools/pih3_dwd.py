#!/usr/bin/env python3
"""pi-H3 DWD (Decoding Without a Decoder) for h3.c: turn the final hidden states h3 dumps with H3_DWD_DUMP=PREFIX
into video frames with the adapter's DWD head (dwd_norm_out + the 8-layer Sol-H3 pixel refiner), on PyTorch MPS,
and mux them with the soundtrack h3 wrote. Port of LakonLab's SolH3DWDHead / sol_h3/model.py (padded-SDPA path).

    pih3_dwd.py PREFIX ADAPTER.safetensors BUNDLE_TRANSFORMER_DIR OUT.mp4

Without -p this can also be driven by tools/pih3.sh, which runs h3 and then this script.
"""
import json, math, os, subprocess, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

NUM_HEADS, HEAD_DIM = 32, 64
DIM = NUM_HEADS * HEAD_DIM
NUM_LAYERS, NORM_EPS, NUM_REG = 24, 1e-5, 4
ROPE_THETA, ROPE_DIM = 100.0, int(HEAD_DIM * 0.75)
WINDOW, BLOCK, T_SHIFT, TIME_NORM = 16, 5, 2, 5
PATCH, PATCH_T, OUT_CH, TRIM = 16, 4, 3, 3
COLOR_MEAN, COLOR_STD = (-0.03, -0.088, -0.188), (0.458, 0.448, 0.45)


def rope(T, H, W, s, st, dev):
    lt = ((torch.arange(T, device=dev) + st) % BLOCK).float()
    ly = ((torch.arange(H, device=dev) + s) % WINDOW).float()
    lx = ((torch.arange(W, device=dev) + s) % WINDOW).float()
    t = (lt + 0.5) / TIME_NORM * 2 - 1
    hy = (ly + 0.5) / WINDOW * 2 - 1
    wx = (lx + 0.5) / WINDOW * 2 - 1
    grid = torch.stack(torch.meshgrid(t, hy, wx, indexing='ij'), -1).reshape(1, -1, 3)
    inv = 1.0 / ROPE_THETA ** torch.arange(0, 1, 6 / ROPE_DIM, dtype=torch.float32, device=dev)
    ang = (2.0 * math.pi * grid[:, :, :, None] * inv[None, None, None, :]).flatten(2, 3).unsqueeze(2)
    return ang.cos(), ang.sin()


def rotate(x, emb):
    cos, sin = (t.to(x.dtype) for t in emb)
    h = cos.size(-1)
    a, b = x[..., :h], x[..., h:2 * h]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, x[..., 2 * h:]], -1)


def partition_valid(T, H, W, s, st, dev):
    Tp = ((T + st + BLOCK - 1) // BLOCK) * BLOCK
    Hp = ((H + s + WINDOW - 1) // WINDOW) * WINDOW
    Wp = ((W + s + WINDOW - 1) // WINDOW) * WINDOW
    idx = torch.zeros(Tp, Hp, Wp, dtype=torch.long, device=dev)
    idx[st:st + T, s:s + H, s:s + W] = torch.arange(1, T * H * W + 1, device=dev).view(T, H, W)
    nt, nh, nw = Tp // BLOCK, Hp // WINDOW, Wp // WINDOW
    w = idx.view(nt, BLOCK, nh, WINDOW, nw, WINDOW).permute(0, 2, 4, 1, 3, 5).reshape(nt * nh * nw, -1)
    return w, (Tp, Hp, Wp, nt, nh, nw)


def window_rows(T, H, W, nb, S, s, st, dev):
    N = T * H * W
    tokens, (Tp, Hp, Wp, nt, nh, nw) = partition_valid(T, H, W, s, st, dev)
    valid = tokens > 0
    blocks = [(max(j * BLOCK - st, 0) // BLOCK, (min((j + 1) * BLOCK - st, T) - 1) // BLOCK) for j in range(nt)]
    grow = torch.tensor([[b * S + i for b in pair for i in range(S)] for pair in blocks], device=dev)
    gval = torch.tensor([[True] * S + [b1 != b0] * S for b0, b1 in blocks], device=dev)
    grow, gval = (t[:, None, None].expand(nt, nh, nw, 2 * S).reshape(-1, 2 * S) for t in (grow, gval))
    token_rows = tokens - 1
    key_rows = torch.cat([token_rows, N + grow], -1)
    key_valid = torch.cat([valid, gval], -1)
    out_rows = torch.arange(token_rows.numel(), device=dev).view(nt, nh, nw, BLOCK, WINDOW, WINDOW).permute(
        0, 3, 1, 4, 2, 5).reshape(Tp, Hp, Wp)[st:st + T, s:s + H, s:s + W].reshape(-1)
    return token_rows.masked_fill(~valid, 0), key_rows.masked_fill(~key_valid, 0), key_valid, out_rows


def global_rows(T, H, W, nb, S, dev):
    N = T * H * W
    tokens = torch.arange(nb * BLOCK * H * W, device=dev).view(nb, -1)
    g = torch.arange(nb * S, device=dev).view(nb, S)
    rows = torch.cat([tokens, N + g], -1)
    valid = torch.cat([tokens < N, torch.ones(nb, S, dtype=torch.bool, device=dev)], -1)
    return rows.masked_fill(~valid, 0), valid


def rms(x, w=None, eps=NORM_EPS):
    y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    return y * w.float() if w is not None else y


class Weights:
    def __init__(self, path, dev, dtype):
        self.f = safe_open(path, 'pt')
        self.dev, self.dtype = dev, dtype

    def __call__(self, k, dtype=None):
        return self.f.get_tensor(k).to(self.dev, dtype or self.dtype)


def sdpa(q, k, v, mask):
    # q (n, Lq, h, d), k/v (n, Lk, h, d), mask (n, Lk) bool; chunked to bound memory
    out = []
    step = 8
    for i in range(0, q.size(0), step):
        o = F.scaled_dot_product_attention(
            q[i:i + step].transpose(1, 2), k[i:i + step].transpose(1, 2), v[i:i + step].transpose(1, 2),
            attn_mask=mask[i:i + step, None, None, :])
        out.append(o.transpose(1, 2))
    return torch.cat(out)


def sol_block(W, p, x, g, shifted, gidx, widx):
    T, H, Wd, _ = x.shape
    nb, S = g.shape[:2]
    N = T * H * Wd
    s, st = (WINDOW // 2, T_SHIFT) if shifted else (0, 0)
    dt = x.dtype
    h = torch.cat([x.reshape(N, DIM), g.reshape(nb * S, DIM)])
    qkv = F.linear(rms(h, W(p + 'norm1.weight')).to(dt), W(p + 'attn.to_qkv.weight'), W(p + 'attn.to_qkv.bias'))
    qkv = qkv.view(-1, NUM_HEADS, 3, HEAD_DIM)
    q = rms(qkv[:, :, 0]).to(dt)
    k = rms(qkv[:, :, 1]).to(dt)
    v = qkv[:, :, 2]
    emb = rope(T, H, Wd, s, st, x.device)
    q = torch.cat([rotate(q[:N][None], emb)[0], q[N:]])
    k = torch.cat([rotate(k[:N][None], emb)[0], k[N:]])
    rows, kmask = gidx
    og = sdpa(q[N:].view(nb, S, NUM_HEADS, HEAD_DIM), k[rows], v[rows], kmask).reshape(nb * S, DIM)
    q_rows, k_rows, key_valid, out_rows = widx
    o = sdpa(q[q_rows], k[k_rows], v[k_rows], key_valid).flatten(0, 1)[out_rows].reshape(N, DIM)
    wo, bo = W(p + 'attn.to_out.weight'), W(p + 'attn.to_out.bias')
    s1, s2 = W(p + 'scale1'), W(p + 'scale2')
    x = x + (F.linear(o, wo, bo) * s1).view_as(x)
    g = g + (F.linear(og, wo, bo) * s1).view_as(g)

    def ff(z):
        u = F.linear(rms(z, W(p + 'norm2.weight')).to(dt), W(p + 'ff.w1.weight'), W(p + 'ff.w1.bias'))
        a, b = u.chunk(2, -1)
        return F.linear(F.silu(a) * b, W(p + 'ff.w2.weight'), W(p + 'ff.w2.bias')) * s2
    xf = x.reshape(N, DIM)
    out = torch.empty_like(xf)
    for i in range(0, N, 16384):
        out[i:i + 16384] = ff(xf[i:i + 16384])
    x = x + out.view_as(x)
    g = g + ff(g.reshape(nb * S, DIM)).view_as(g)
    return x, g


def main():
    prefix, adapter, bundle, out = sys.argv[1:5]
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    dt = torch.bfloat16
    t0 = time.time()
    meta = json.load(open(prefix + '.json'))
    lt, lh, lw = meta['latent_t'], meta['latent_h'], meta['latent_w']
    th, tw = lh // 2, lw // 2
    raw = np.fromfile(prefix + '.hidden', dtype=np.uint16).reshape(meta['video_rows'], meta['hidden'])
    assert meta['video_rows'] == lt * th * tw, (meta, lt * th * tw)
    hidden = torch.from_numpy((raw.astype(np.uint32) << 16).view(np.float32)).to(dev)
    W = Weights(adapter, dev, dt)
    # pruned time table from the bundle
    idx = json.load(open(os.path.join(bundle, 'model.safetensors.index.json')))['weight_map']
    table = safe_open(os.path.join(bundle, idx['adaln_t_table']), 'pt').get_tensor('adaln_t_table').float()
    pos = min(max(meta['time'], 0.0), 1.0) * (table.shape[0] - 1)
    lo = min(int(math.floor(pos)), table.shape[0] - 2)
    temb = torch.lerp(table[lo], table[lo + 1], pos - lo).to(dev)
    # dwd_norm_out: LayerNorm (no affine) * (1 + scale) + shift, scale/shift = linear(silu(temb))
    emb = F.linear(F.silu(temb), W('dwd_norm_out.linear.weight', torch.float32), W('dwd_norm_out.linear.bias', torch.float32))
    scale, shift = emb.chunk(2)
    feat = F.layer_norm(hidden, (hidden.size(-1),), eps=1e-5) * (1 + scale) + shift
    del hidden
    # feature expansion onto Sol tokens: each DiT token (32 px) -> 2x2 Sol tokens (16 px)
    P = 'dwd_pixel_refiner.'
    x = F.linear(feat.to(dt), W(P + 'feature_expand.weight'), W(P + 'feature_expand.bias'))
    del feat
    x = x.view(lt, th, tw, 2, 2, DIM).permute(0, 1, 3, 2, 4, 5).reshape(lt, th * 2, tw * 2, DIM)
    T, H, Wd = x.shape[:3]
    nb = (T + BLOCK - 1) // BLOCK
    g = torch.cat([W(P + 'register_tokens')[0], torch.zeros(1, DIM, device=dev, dtype=dt)])
    g = g[None].expand(nb, -1, -1).contiguous()
    S = g.shape[1]
    gidx = global_rows(T, H, Wd, nb, S, dev)
    widx = {sh: window_rows(T, H, Wd, nb, S, *((WINDOW // 2, T_SHIFT) if sh else (0, 0)), dev) for sh in (False, True)}
    nblocks = len({k.split('.')[2] for k in W.f.keys() if k.startswith(P + 'blocks.')})
    for i in range(nblocks):
        index = NUM_LAYERS - nblocks + i
        x, g = sol_block(W, f'{P}blocks.{i}.', x, g, index % 2 == 1, gidx, widx[index % 2 == 1])
    x = F.layer_norm(x.float(), (DIM,), W(P + 'norm_out.weight', torch.float32), W(P + 'norm_out.bias', torch.float32), NORM_EPS).to(dt)
    # project: first latent of every 5-latent block -> 1 frame, the others -> 4 frames
    frames = []
    for t in range(T):
        if t % BLOCK == 0:
            y = F.linear(x[t], W(P + 'first_frame_proj_out.weight'), W(P + 'first_frame_proj_out.bias'))
            n = PATCH_T - TRIM
        else:
            y = F.linear(x[t], W(P + 'proj_out.weight'), W(P + 'proj_out.bias'))
            n = PATCH_T
        y = y.view(H, Wd, OUT_CH, n, PATCH, PATCH).permute(3, 2, 0, 4, 1, 5).reshape(n, OUT_CH, H * PATCH, Wd * PATCH)
        frames.append(y.float())
    video = torch.cat(frames)  # (F, 3, H, W), Sol-normalized
    mean = torch.tensor(COLOR_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(COLOR_STD, device=dev).view(1, 3, 1, 1)
    video = (video * std + mean).clamp(-1, 1).add(1).mul(0.5)
    rgb = (video.permute(0, 2, 3, 1).clamp(0, 1) * 255 + 0.5).to(torch.uint8).cpu().numpy()
    if dev.type == 'mps':
        torch.mps.synchronize()
    t1 = time.time()
    am = json.load(open(prefix + '.audio.json'))
    pcm = np.fromfile(prefix + '.pcm', dtype=np.float32).reshape(am['channels'], am['samples'])
    wav = prefix + '.wav'
    import wave
    with wave.open(wav, 'wb') as wf:
        wf.setnchannels(am['channels']); wf.setsampwidth(2); wf.setframerate(am['sample_rate'])
        wf.writeframes((np.clip(pcm.T, -1, 1) * 32767).astype('<i2').tobytes())
    nf, hh, ww = rgb.shape[:3]
    vf = [] if (ww, hh) == (am['width'], am['height']) else ['-vf', f"scale={am['width']}:{am['height']}:flags=lanczos"]
    cmd = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{ww}x{hh}',
           '-r', str(am['fps']), '-i', '-', '-i', wav, *vf, '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p',
           '-c:a', 'aac', '-b:a', '192k', '-shortest', out]
    subprocess.run(cmd, input=rgb.tobytes(), check=True)
    print(f'DWD head: {nf} frames {ww}x{hh} from {T}x{H}x{Wd} Sol tokens, {nblocks} layers, '
          f'{t1 - t0:.1f}s on {dev}; mux {time.time() - t1:.1f}s -> {out}')


if __name__ == '__main__':
    main()
