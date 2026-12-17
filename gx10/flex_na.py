"""3-D neighborhood attention (NATTEN na3d semantics, stride/dilation 1, non-causal) on torch flex_attention.

One BlockMask per (T, H, W, kernel) is built once and cached, and flex_attention is compiled once, so a tiled
decoder does not recompile per tile (NATTEN's Flex backend rebuilds its mask_mod each call, hits dynamo's
recompile limit and falls back to dense math attention: tens of GB on a 1152x1536 decode).
"""
import time

import torch
import torch._dynamo
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

# a tiled, multi-stage decoder meets a dozen-plus (T, H, W) shapes; the default limit of 8 recompiles sends
# the rest to eager flex_attention, which computes dense attention
torch._dynamo.config.recompile_limit = 512
torch._dynamo.config.cache_size_limit = 512
if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
    torch._dynamo.config.accumulated_recompile_limit = 8192

_flex = torch.compile(flex_attention, dynamic=False)
_masks = {}


def _ks(k):
    return (k, k, k) if isinstance(k, int) else tuple(int(x) for x in k)


def _block_mask(T, H, W, kernel, device):
    key = (T, H, W, kernel, str(device))
    bm = _masks.get(key)
    if bm is not None:
        return bm
    kt, kh, kw = kernel

    def coords(idx):
        t = idx // (H * W)
        r = idx % (H * W)
        return t, r // W, r % W

    def start(i, L, k):
        # NATTEN: the window is centred and shifted inward at the borders so it always holds k positions
        return torch.clamp(i - k // 2, 0, L - k)

    def mask_mod(b, h, q_idx, kv_idx):
        qt, qh, qw = coords(q_idx)
        kt_, kh_, kw_ = coords(kv_idx)
        st, sh, sw = start(qt, T, kt), start(qh, H, kh), start(qw, W, kw)
        return ((kt_ >= st) & (kt_ < st + kt) & (kh_ >= sh) & (kh_ < sh + kh) &
                (kw_ >= sw) & (kw_ < sw + kw))

    N = T * H * W
    t0 = time.time()
    # create_block_mask evaluates mask_mod over all N x N pairs: hours for the decoder's last stage (millions of
    # tokens). The window is a box, so each query block's candidate KV blocks follow from geometry: for every
    # frame the block can see, the rows it can see form one contiguous token run. All listed blocks are
    # "partial" and mask_mod trims them exactly.
    bm = _geometric_block_mask(T, H, W, kernel, mask_mod, device)
    _masks[key] = bm
    print(f"flex_na: new shape T{T} H{H} W{W} k{kernel} ({len(_masks)} so far), mask {time.time() - t0:.1f}s", flush=True)
    return bm


BLOCK = 128


def clear():
    """Drop cached BlockMasks (the decoder's last stage holds ~3 GB each)."""
    _masks.clear()


def _geometric_block_mask(T, H, W, kernel, mask_mod, device):
    import numpy as np
    from torch.nn.attention.flex_attention import BlockMask

    kt, kh, kw = kernel
    hw = H * W
    N = T * hw
    QB = (N + BLOCK - 1) // BLOCK
    first = np.arange(QB, dtype=np.int64) * BLOCK
    last = np.minimum(first + BLOCK, N) - 1
    tf, tl = first // hw, last // hw
    hf, hl = (first % hw) // W, (last % hw) // W
    same_frame = tf == tl
    hmin = np.where(same_frame, hf, 0)
    hmax = np.where(same_frame, hl, H - 1)
    ts = np.clip(tf - kt // 2, 0, T - kt)
    te = np.clip(tl - kt // 2, 0, T - kt) + kt - 1
    hs = np.clip(hmin - kh // 2, 0, H - kh)
    he = np.clip(hmax - kh // 2, 0, H - kh) + kh - 1
    span_t = te - ts + 1                                     # frames each query block can see
    max_t = int(span_t.max())
    ranges = []                                              # per frame offset: [QB] start/end kv block
    for dt in range(max_t):
        t = ts + dt
        valid = t <= te
        b0 = (t * hw + hs * W) // BLOCK
        b1 = (t * hw + (he + 1) * W - 1) // BLOCK
        ranges.append((np.where(valid, b0, 0), np.where(valid, b1, -1)))
    # merge the runs of consecutive frames (they can touch/overlap when a frame is smaller than a block)
    rows = []
    for q in range(QB):
        idx = []
        for b0, b1 in ranges:
            s, e = int(b0[q]), int(b1[q])
            if e >= s:
                if idx and s <= idx[-1]:
                    s = idx[-1] + 1
                idx.extend(range(s, e + 1))
        rows.append(idx)
    M = max(len(r) for r in rows)
    kv_idx = np.zeros((QB, M), dtype=np.int32)
    kv_num = np.zeros((QB,), dtype=np.int32)
    for q, r in enumerate(rows):
        kv_idx[q, :len(r)] = r
        kv_num[q] = len(r)
    kv_num_t = torch.from_numpy(kv_num).to(device)[None, None]
    kv_idx_t = torch.from_numpy(kv_idx).to(device)[None, None]
    return BlockMask.from_kv_blocks(kv_num_t, kv_idx_t, BLOCK_SIZE=BLOCK, mask_mod=mask_mod, seq_lengths=(N, N))


def na3d(query, key, value, kernel_size, scale=None, **_ignored):
    """query/key/value: [B, T, H, W, heads, D] -> same shape."""
    # dynamo's limits can be per thread (an HTTP server calls from worker threads): set them where we run
    torch._dynamo.config.recompile_limit = 512
    torch._dynamo.config.cache_size_limit = 512
    B, T, H, W, NH, D = query.shape
    kernel = tuple(min(k, L) for k, L in zip(_ks(kernel_size), (T, H, W)))
    bm = _block_mask(T, H, W, kernel, query.device)
    q, k, v = (x.reshape(B, T * H * W, NH, D).transpose(1, 2).contiguous() for x in (query, key, value))
    o = _flex(q, k, v, block_mask=bm, scale=scale)
    return o.transpose(1, 2).reshape(B, T, H, W, NH, D)
