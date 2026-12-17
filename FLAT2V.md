# FLAT2V — first frame, last frame, audio → video

MiniMax-H3 does not lip-sync to a soundtrack you give it. `--ref-audio` clones a
voice; the *words* come out of the text prompt and are denoised from noise
alongside the video. That is why lip sync used to be a lottery and why every
acceleration knob used to wreck the speech: the audio target was the only branch
in the packed layout with nothing anchoring it.

FLAT2V drives h3 in a mode where the audio is an **input**.

## The recipe

```sh
H3_DIT_VARIANT=FL2VA \
H3_AUDIO_ANCHOR=1 \
H3_REF2VA_ANCHOR=1 \
H3_REF2VA_ANCHOR_LAST=2 \
H3_VAE_INT8_FFN=1 \
./h3 -d ./MiniMax-H3-turbo-int8 -p "<the spoken line> (English scene description)" \
  --ref-image head_3to4.png --ref-image head_3to4.png \
  --ref-audio voice_fitted.wav \
  --width 384 --height 512 --frames 158 --steps 3 \
  --use-int8-row-fc2 -o out.mp4
```

51 s for 6.6 s of 384×512 video on an M5 Max cold, **39 s** for every take after
the first in one resident process, against 417 s unaccelerated.
`tools/flat2v.py` wraps all of it; `tools/take_report.py` grades the result.

### What each part is doing

| | |
|---|---|
| `H3_DIT_VARIANT=FL2VA` | FL2VA and the base text-to-audio-video transformer are **the same weights** — see below — so this network already generates a soundtrack; a `REF_AUDIO` segment is new to it, and it parses one anyway because all three checkpoints share one conditioning grammar. Ref2VA is the genuinely separate fine-tune, and it drops a frame anchor by frame 2 where FL2VA carries it through the clip. FL2VA also has the stronger turbo LoRA (v1.1 768p vs v0.1). |
| `H3_AUDIO_ANCHOR=1` | Replaces the target audio rows with the reference on its own flow-matching trajectory after every Euler step. `x_s = (1-s)·x₀ + s·ε` is closed form, so this is exact and free. At the last step `s = 0` and those rows *are* the reference. |
| `H3_REF2VA_ANCHOR=1` | Gives reference 1 the RoPE time coordinate target frame 0 will receive. An anchor is one number: keyframes and references take the same path through the DiT and differ only in that coordinate. |
| `H3_REF2VA_ANCHOR_LAST=2` | Same for the last frame. The same image can serve both ends. |
| English scene description | If the prompt is the script, direction written in the spoken language gets spoken. Written in another language it conditions the picture silently. A positive description also removes burned-in subtitles where negation does nothing. |

## Sharp edges

**Attention is not bandwidth-bound, and a bigger Q tile does not help.** The
DiT's attention runs at 36-46 TFLOP/s against 94 TFLOP/s for the linear layers,
and it is 60% of the denoise, so it is the obvious thing to attack. The obvious
theory is traffic: MLX's steel kernel uses a 64-row Q tile, every tile re-reads
the whole of K and V, and at 158 frames that is 246 passes over 451 MB per
layer -- 5,550 GB per step, which at 614 GB/s is 9.04 s against a measured
9.67 s. 94% of the roofline looks like proof.

It is not. Doubling the Q tile to 128 halves that traffic and should nearly
halve the time. Instantiating the kernel at BQ=128 with eight simdgroups rather
than four -- which keeps `TQ == 1`, so registers per thread are unchanged --
makes it **slower at every length**: 28.1 s to 30.0 s at 107 frames, 51.9 to
52.8 at 158, 63.8 to 69.4 at 175. The agreement with the roofline was a
coincidence. Concurrent threadgroups work on the same head's K and V, the cache
hierarchy already coalesces the re-reads, and the DRAM traffic was never 246
full passes.

So the suspect became the shape of attention's matmuls rather than their size:
`QK^T` reduces over D = 128 and `PV` over BK = 32, where fc1 and fc2 reduce over
5376 and 14336. `tests/bench_dtype.c` times both dtypes against one real DiT
shape while sweeping the reduction depth, and settles it:

| reduction depth K | bf16 | int8 | int8 / bf16 |
|---|---|---|---|
| 128 | 53.3 | 47.4 | **0.89x** |
| 256 | 63.8 | 89.2 | 1.40x |
| 512 | 64.5 | 107.5 | 1.67x |
| 1024 | 64.7 | 114.8 | 1.78x |
| 2048 | 63.1 | **120.1** | 1.90x |
| 5376 | 63.5 | 114.9 | 1.81x |

**The M5 matrix units do have a native int8 mode worth 1.9x** -- MLX cannot show
this because its quantized matmul dequantises first, and reports int8 (54) as
slower than bf16 (61). But the gain needs a deep reduction to pay for the
per-call activation quantisation, and at K = 128 int8 is *slower* than bf16.
Attention reduces over 128 and 32. **An int8 attention in the style of
SageAttention would make this hardware slower, not faster**, which is the
opposite of the result on Blackwell and worth knowing before anyone tries it.

That first sweep held the output at 21504 columns while varying K, which
conflated two separate effects, and it took two more benchmarks to separate
them. `tests/bench_shape.c` sweeps both dimensions and shows int8 losing badly
whenever the output is narrow -- 0.26x at the 128x128 shape QK^T actually has.
But every int8 entry point here re-quantises its activations on each call,
where a fused attention kernel would quantise Q and K once per head and reuse
them across every tile. `tests/bench_qk.c` times the matmul with that cost
removed:

| K | N | bf16 | int8 (with quantisation) | int8 (matmul alone) |
|---|---|---|---|---|
| 128 | 128 | 45.1 | 10.9 | **49.5 — 1.10x** |
| 128 | 2048 | 53.4 | 42.9 | 54.8 — 1.03x |
| 5376 | 128 | 43.6 | 28.4 | **77.0 — 1.76x** |
| 5376 | 21504 | 63.1 | 119.1 | 120.2 — 1.91x |

**int8 needs a deep reduction, not a wide output.** The wide output is what
amortises the quantisation pass; the reduction depth is what the matrix units
care about, because an int8 matmul accumulates in int32 and pays a dequantise
and rescale when the reduction ends. At K = 5376 that epilogue is noise even
with a 128-wide output; at K = 128 it is most of the work.

So an int8 attention is worth **10%** on QK^T, which reduces over D = 128, and
less than nothing on PV, which reduces over BK = 32. SageAttention is a large
win on Blackwell because the tensor cores themselves double with each narrower
dtype; here the gain has to be amortised and attention has nothing to amortise
it over. Writing one would buy a tenth of 35% of the runtime for a real risk to
the audio-driven mouth. **Not worth doing.**

Short reductions cost bf16 only 16% (53.3 against an asymptote of 63.5), so they
do not explain attention's 36-46 TFLOP/s either: the rest is softmax, the online
rescaling and the row reductions, real work the FLOP count ignores. The
conclusion stands that the attention kernel is already close to what bf16
matrix units can do at D = 128, and every lever left is elsewhere -- the
resident worker, the video VAE decode, and the step count.

**`H3_VAE_INT8_FFN=1` is not a nicety — without it the decoder costs more than
the whole DiT.** It is in the recipe above and it is the easiest line to drop
when writing a command by hand. Same clip both ways, 243 frames at 608×352,
3 steps: video VAE decode **69.2 s without it, 16.9 s with it — 4.1x** — turning
a 120.5 s run into 74.9 s. Omitting it does not just cost time, it moves the
bottleneck and invites the wrong conclusion: a profile taken without the flag
says the decoder is 57% of the run and the DiT only 36%, when the truth is 22%
and 58%.

**The voice clip length is exact.** It must encode to `round(frames·40/24)` audio
latent frames. 158 frames wants **6.575 s**, not 158/24 = 6.583 s. h3 refuses a
mismatch rather than misaligning.

**`--frames` must be 5 + 17k.** `h3_video_latent_t` is `((f-5)/17)·5 + 2`: a head
chunk of 2 latent frames spanning 5 real frames (1+4), then chunks of 5 spanning
17 (1+4+4+4+4). Legal: 158, 175, 192, … 311, 328. Ask for anything else and h3
rounds up, and then the fitted voice no longer matches.

**The video VAE encoder is chunk-unaware.** It downsamples time uniformly by 4,
so it is only chunk-correct when handed exactly one chunk. Encoding a 158-frame
clip returns 40 latent frames where the DiT wants 47.

**Crop to the head, not to the room — it also stops the subtitles.** Burned-in
captions were blamed on prompt wording at first. Crossing crop against prompt
says otherwise: **0 of 16** head-crop takes carry a caption and **13 of 17** wide
ones do, and the head crop stays clean even when the prompt tells it it is a wide
clinic shot. Canvas and seed only modulate the wide crop's odds. A caption
belongs to the model's prior for a short-form social clip, and what selects that
prior is what the shot looks like, not what the prompt claims about it. Grade it
with `tools/subtitle_rate.py`.

Confirmed on a second subject months later. A night-market vlogger at 608×352,
the wide framing — woman at screen-left, the stall and its signage filling the
right half — carried burned-in Mandarin captions on **8 runs out of 8**, across
T2VA and FL2VA, 3 and 6 steps, and whether the prompt named the line or was
English only. Reframed to head-and-shoulders with the aisle reduced to bokeh
behind her, the same prompt and seed: **0 of 3**. Negation in the prompt ("no
subtitles, no captions, no on-screen text") did nothing in either framing, as
the recipe table already says. Note also that a poster cropped from a captioned
take carries its caption band into every anchored run that uses it — the
cheapest fix there is to generate the poster with a 22-frame clip rather than
harvest one.


**Crop to the head, not to the room.** The DiT's cost is tokens and a token is
32×32 px of canvas, so at 480×640 the shirt, tie, bookshelf and certificates are
paying for 300 tokens a frame. A head-and-shoulders crop at 384×512 gives a face
292 px tall (56.9% of the frame) against 222 px (34.7%) for the wide crop at
480×640 — 31% more face for 36% fewer tokens, 62 s against 93 s. The anchors get
sharper too: 3.69–3.90 mean |pixel| against the wide crop's 5.00 at the same
canvas.

**But there is a canvas floor at 384×512 (192 tokens a frame).**

| canvas | tokens | wall | seeds good | anchor 0 |
|---|---|---|---|---|
| 480×640 | 300 | 101 s | 1/1 | 3.20 |
| 416×544 | 221 | 70 s | 1/1 | 4.05 |
| **384×512** | 192 | **62 s** | **4/4** | 3.69–3.90 |
| 352×448 | 154 | 48 s | 2/3 | 3.89–4.01 |
| 320×416 | 130 | 41 s | 1/2 | 5.32–5.68 |
| 288×384 | 108 | 38 s | 0/2 | 5.38–6.80 |
| 192×256 | 48 | 24 s | 0/1 | 10.11 (tail 17.75) |

The control: 288×384 with the **old wide framing** froze as well (aperture
0.0012), so the floor is the canvas and not what is in it. `h3_adapt_canvas`
normalises every request to a 768-pixel short edge — 288 is far outside anything
the checkpoint saw, and the failure is the same fixed point as the layer trim.

**References are cropped, never resized.** h3 reads conditioning images with
`H3_IMAGE_FIT_STRETCH`. A 497×589 crop squeezed into 384×512 narrows the face 11%
for the whole clip.

**Downmix to mono on the way out.** The audio latent is `[32,2,T]` and the DiT
denoises both channels from independent noise, so the L−R difference is pure
artifact: −17.3 dB side-to-mid against a mono reference.

## Grading a take

`tools/take_report.py` prints four numbers. The one that matters most is the one
that took longest to find:

- **aperture** — inner-lip gap over mouth width, s.d. over the clip. Two
  thresholds. **0.05** is the photograph line: below it nothing moves at all.
  **0.088** is the good line, calibrated on two human judgements rather than a
  study — a listener called a 0.0685 take poor and a 0.0926 take very good, same
  face, same canvas. In between, the mouth moves but under-articulates.
  **Check this first.** A still photograph with the
  soundtrack muxed onto it passes every other check: its anchors are perfect
  because nothing moved, its scene is stable for the same reason, and its
  soundtrack is exact because the soundtrack is an input.
- **anchor0 / anchorN** — mean |pixel| against the reference still. Both near 4,
  which is h3's own run-to-run noise.
- **head** — face-centroid travel between frames, in thousandths of a face
  width. **The most sensitive number here**, and the one a viewer reacts to.
  Below **2.5** the head reads as a mannequin. Everything that reuses or skips
  DiT work lands at 1.07–2.00 (core reuse at 2, 3 and 4 steps; 2 steps on its
  own); the recipe lands at 2.98–6.39. A 2-step take passed aperture at 0.0945
  and was a mannequin at 1.73.
- **scene** — mean |pixel| between consecutive frames. Low is good; the camera is
  locked off, so this is drift. It is *not* an articulation measure — it ranked a
  frozen-mouth take 15× above a correctly articulating one. It is also **not
  comparable across framings**: the same head movement fills far more of a tight
  crop, so the identical config reads 0.86 wide and 3.10 tight at one canvas.
- **audio r** — 0.9704–0.9705 on every anchored take ever run here. The missing
  0.03 is the audio VAE round trip, not the anchor.

## Knobs

**Engine (`flat2v.py run --engine`, default `auto`).** `auto` runs pi-H3 1.5 2-step DWD (`tools/pih3.sh`, the video
VAE replaced by the adapter's pixel head) when only frame 0 is pinned and turbo 3-step when the first and last frames
both are. Six-scenario sweep in `outputs/pih3/sweep`: pi2 is 35-40% faster everywhere (36 s against 60 s on the
doctor close-up), articulates more (turbo under-articulated the 11.5 s lion take at 0.069), keeps the framing where
turbo pushed in on a face, and won 9 of 12 judge first places -- except the take pinned at both ends, where both
judges preferred turbo. `--engine turbo|pi2|pi4` forces one; pi takes are written as `take_sN_pi2.mp4`.

| Knob | Verdict |
|---|---|
| turbo, 3 steps | **Take it.** Articulation is flat from 2 to 5 steps (aperture 0.091–0.104, which is the seed spread), because the soundtrack is an input and both end frames are pinned. h3 refuses fewer than 2. |
| but not 2 steps | 43 s instead of 51, and visibly waxier: face-region high-frequency energy 0.797 against 0.983 at 4 steps, outside the 0.935–1.064 seed spread. 3 steps sits at 0.955, inside it. Aperture cannot see this — it is texture, not movement. |
| `H3_VAE_INT8_FFN=1` | **Take it.** Video decode 54.1 s → 13.3 s at 480×640. |
| `--core-reuse 4` | **No — off by default.** It stops the head moving, which a viewer calls unnatural before any mouth measure complains: head motion 1.07–2.00 against 3.78–4.28 without it, at every step count tried. It also costs the mouth. It looked like the one accelerator worth having on the wide crop (93 s → 73 s for ~10% of the mouth movement) and is much worse on the head crop: aperture 0.0685 and face detail 0.788 at 4 steps against 0.0926 and 0.982 for plain 3 steps, and a listener called it poor before the metric threshold did. Still costs at 3 steps: 0.0762 and 0.0843 across two seeds. It holds one DiT core across steps, so it damages whatever changes fastest — and on a tight crop the mouth is 57% of the frame instead of 35%. Saving 7 s of 51 is not worth it. |
| `H3_STEEL_ATTN=1` | Off below ~600 tokens a frame. Costs 7.6% at 480×640 (300 tokens); pays at 1152×640 (858). |
| `--layers` | **No.** Buys no measurable time (l50 93 s, l45 88–101 s, l35 74–84 s — a 4-step run is dominated by model load, text encoding and VAE decode) and froze the mouth in 8 of 16 cells, non-monotonically in depth. |
| `--token-reduction` | **No.** Damages the anchors themselves: frame 0 4.25 → 5.70, tail 4.02 → 6.92. |
| `H3_AUDIO_ANCHOR=clean` | **No.** Handing the video the clean audio at step 0 is fine at full depth and collapses the mouth the moment anything else is trimmed. |
| `H3_VIDEO_INIT_SIGMA` | **No.** Seeding from a static clip (SDEdit) fails 5 for 5 even with the still laid out correctly — the remaining steps add texture, not motion. Motion has to be committed near σ=1, which is where the turbo LoRA already removed the steps. |

## Measured

| | head 384×512, 6.6 s | wide 480×640, 6.6 s | wide 480×640, 13.7 s |
|---|---|---|---|
| recipe | **62 s** | 93 s | 299 s |
| + `--core-reuse 4` | 44 s *(rejected: under-articulates)* | 73 s | — |
| aperture | 0.091–0.104 | 0.112 | 0.108 |
| anchor 0 / tail | 3.7–3.9 / 4.0–4.2 | 4.32 / 4.12 | 4.30 / 4.25 |
| tail lock vs no tail anchor | — | 4.12 (13.3) | 4.25 (8.39) |

Long form is linear instead: 26.3 s in **3m 20s** as four chained segments,
where one take of that length extrapolates to ~18 minutes — see below.

Replicated at seeds 42, 7 and 3; at three resolutions plus the head-crop ladder;
at two clip lengths; and on both the full and the stripped text encoder.

## The stripped text encoder

`h3_text_encoder.c` sets `TEXT_LAYERS = 50` and consumes hidden states, not
logits. Language layers 50–63 (12.72 GB) and `lm_head` (1.45 GB) appear nowhere
in the C or Metal sources. `tools/strip_text_encoder.py` removes them:
62.13 GB → 47.97 GB, no code change, verified on four cells against the full
bundle. The originals are kept beside the slim ones as `text_encoder_full/`.

Revert:

```sh
for B in MiniMax-H3 MiniMax-H3-turbo-int8; do
  for V in FL2VA Ref2VA; do
    rm -rf $B/$V/text_encoder && mv $B/$V/text_encoder_full $B/$V/text_encoder
  done
done
```

## Residency: run every seed in one process

`h3_cache_set_enabled(ctx, 1)` appears in exactly one place in the tree —
`h3_cli_run`. Interactive mode caches the prepared DiT, the text embedding, the
video decoder and the whole conditioning; every one-shot `-p` invocation throws
all of it away and pays ~10 s of weights plus ~3 s of reference encoding again.

Measured on the 3-step recipe: **51.0 s, then 39.4, then 39.4.**

`flat2v.py run --seeds 42,7,3` now does this automatically; `--no-resident`
restores one process per seed.

This needed a fix in h3 itself. The audio anchor is the raw `[32,2,T]` encoder
output, a different object from the patchified `REF_AUDIO` condition rows the
cache already held — so on a cache hit the anchor had nothing to write into the
target audio rows and the run refused outright with *"H3_AUDIO_ANCHOR needs a
--ref-audio clip encoded in this run"*. `conditioning_audio_anchor` is now
stored and restored alongside the rest.

## The int4 text encoder

`tools/quantize_text_encoder_int4.py` writes a bundle h3 loads directly:
**48 GB → 15 GB**, no code change to the caller.

**This is now the default, and it is the only text encoder on disk.** The swap
was made in place, inside `<bundle>/<variant>/text_encoder`, rather than by
changing anyone's `-d` argument — so the CLI, the REPL and `flat2v.py` all get it
without knowing.

The BF16 originals were then deleted to reclaim 110 GB. That is safe only
because they were byte-identical to the public release: `MiniMaxAI/MiniMax-H3`
on Hugging Face is public and ungated, all 14 shard sizes matched, and shard 14
hashed to `e45b6c9998c77ee5a6577f9f47bc76416c1d4d387169e50c4c9d3134ea51b13b` on
both sides. FL2VA and Ref2VA carried the *same* text encoder files here — one
set of inodes hardlinked four ways — so one download serves every bundle.

To go back:

```sh
tools/restore_text_encoder.sh slim   # re-download 63 GB, strip, relink
tools/restore_text_encoder.sh full   # re-download and use as-is
tools/restore_text_encoder.sh int4   # only if text_encoder_int4 is gone too
```

Nothing else in the bundle is re-downloadable: the `transformer` in
`MiniMax-H3-turbo-int8` is locally quantised and patched. Do not delete that.

Per projection `<name>` of shape [rows, cols]:

| tensor | dtype | shape | |
|---|---|---|---|
| `<name>.q4` | U8 | [rows, cols/2] | two weights a byte, low nibble first, stored as q+8 |
| `<name>.q4s` | F16 | [rows, cols/32] | one absmax scale per group of 32 along the input axis |

The original BF16 tensor is dropped, so a bundle is int4 or it is not — the
loader reaches the int4 path by the BF16 name lookup *failing*, which makes a
half-quantised checkpoint impossible to ship by accident. The group size is not
recorded anywhere; it is implied by the two shapes.

Only the 350 language-layer projections are touched. Norms are 1-D,
`embed_tokens` is a lookup rather than a matmul, and the vision tower is 1.11 GB.

**No new Metal.** On this hardware the weight buffer is unified memory, so the
dequantisation writes straight into the same bytes the GPU will read: sixteen
products are all the distinct values a group of 32 can take, so the inner loop
is a 16-entry table build and then two lookups a byte. Two load paths had to
learn it — `load_2d` and the prefetching lane reader.

Measured, 3-step recipe at 384×512, seed 42:

| | BF16 | int4 g32 |
|---|---|---|
| text encoder on disk | 48 GB | **15 GB** |
| bytes read per run | 47 GiB | 14 GiB |
| Qwen text encoder wall | 5.50 s | 4.2–4.5 s |
| peak GPU memory | 3.73 GiB | 3.73 GiB *(it already streamed)* |
| aperture | 0.1003 | 0.1048 / 0.0929 / — |
| anchor 0 / tail | 3.52 / 3.69 | 3.55 / 3.73 |

Frame difference from the BF16 take: **3.28** mean |pixel|, against **2.57** for
two BF16 runs of the same command and **5.51** for a change of seed. So int4 is
1.3× the nondeterminism floor and 0.6× a seed change.

What it buys is the footprint, which was the point. Peak memory does not move:
the text encoder already streamed layer by layer at 3.73 GiB, so int4 halves
neither that nor the DiT's 19.7 GiB.

## Quantising the text encoder — the accuracy study that preceded it

`h3_text_encoder.c` is BF16 end to end — every projection calls
`h3_gpu_linear_bf16`. The tree has a deep int8 stack (the DiT and video VAE use
it) and **no int4 anything**, so Q4 is a new-kernel project. Before writing it,
`tools/fakequant_text_encoder.py` answers whether it is worth writing: round the
350 language-layer projections through the grid, store them back as BF16, run
the unchanged pipeline.

| grid | weight error | language layers | aperture | frames moved vs BF16 |
|---|---|---|---|---|
| BF16 (today) | — | 48.76 GB | 0.1154 | 4.25 *(itself, twice)* |
| int8 per-row | 9.58% | 24.43 GB | 0.1123 | 5.44 |
| int8 g128 | 0.74% | 24.76 GB | 0.1120 | 4.34 |
| int4 g16 | 8.96% | 15.24 GB | 0.1130 | **3.52** |
| **int4 g32** | 10.53% | **13.71 GB** | 0.1099 | 4.68 |
| int4 g64 | 11.94% | **12.95 GB** | 0.1127 | 5.58 |

Every row is inside h3's own run-to-run nondeterminism, and one int4 row is
below it. Swapping between two *equivalent BF16 bundles* moves the frames 5.48
— more than int4 g32 does. The picture cannot tell.

What it buys is residency, not speed: the Qwen text encoder is 5.4 s of a 93 s
run and streams 47 GiB doing it. int4 g32 makes the bundle ~16 GB including
norms, embeddings and the vision tower — the difference between keeping it
resident on a 128 GB machine (where the DiT peaks at 20.8 GiB and the video VAE
at 15.8 GiB) and re-streaming it every run, plus maybe 3 s of the 93.

Remaining work is entirely Metal: an int4 group-wise matmul, its dequant path,
and a loader. `h3_gpu_quantize_weight_int8` and `h3_gpu_linear_int8_bf16` are
the shape to copy.

## Long form: chain segments, don't lengthen the clip

Attention is quadratic in the packed sequence and the sequence is mostly video
tokens, so 2.08× the frames costs 4.8× the time — **158 frames in 62 s, 328 in
299 s**. Four chained 158-frame segments cover **26.3 s in 3m 20s**; one take of
that length, on the same curve, is around eighteen minutes.

The seam is free because of two things the recipe already does. The soundtrack
is an *input*, so slicing it and reassembling needs no blending. And a frame
anchor is just a RoPE time coordinate on a reference image, so handing segment
N+1 the last frame of segment N as its **first** anchor is the ordinary
mechanism, not a special case.

```sh
tools/flat2v_long.py init --voice long.wav --ref head_3to4.png \
  --prompt "<script> (English scene description)" --out run/
tools/flat2v_long.py run  run/          # drives one resident REPL
tools/flat2v_long.py check run/
```

### Keep the poster as the last anchor

Each segment's first anchor is the previous segment's *output*, so errors
compound — the classic autoregressive drift. Keeping the **original poster as
every segment's last anchor** bounds it: no segment is ever more than one hop
from the original.

| segment | `--tail poster` | `--tail none` | seam step | typical step |
|---|---|---|---|---|
| 1 | 3.55 | 3.76 | — | 1.22 |
| 2 | 4.78 | 18.50 | 2.97 | 1.31 |
| 3 | 5.32 | 21.95 | 3.02 | 0.97 |
| 4 | 5.23 | 24.47 | 2.91 | 1.01 |

Distance is mean |pixel| against the original poster, 26.3 s, seed 42. With the
tail anchor it rises once and flattens; without it, it climbs and keeps
climbing. The seam measures ~3 against a within-segment step of ~1.2, which is
the same magnitude as h3's own reproduction error for *any* anchor — the four
frames across a seam show continuous pose, expression and background.

Cost: 45.4–46.4 s/segment with `--tail none`, 50.4–55.4 s with `--tail poster`.
Take the poster.

### Cut in the pauses, not on the clock

`tools/cutplan.py`. Legal lengths are 5+17k — about 0.71 s apart — so every
boundary carries ~±0.35 s of slack, which is almost always enough to reach a
breath. Spending that slack is a shortest path over the 40 Hz audio lattice:

```
cost = RMS in a 200 ms window at the boundary (over the clip's mean)
     + 1.2 · how far this span is from the target (long side weighted 1.6)
```

`init --cut silence` is the **default**; `--cut clock` restores the fixed-length
plan. `cutplan.py VOICE` prints both plans and their boundary loudness.

**This is not about the visible seam.** With `--tail poster` the seam looks the
same either way — measured 2.76–2.92 for a clock cut against 2.97–3.04 for a
silence cut, and the boundary frame's mouth is closed in both (0.001–0.003).
The poster anchor *forces* it closed. Drop the tail anchor and the same clock
cut leaves the mouth wide open at every boundary (0.219–0.306), which is what
the audio actually says — so the anchor and the audio are in direct conflict at
every seam.

**The damage lands in the middle of the segment, not at its edge.** Same voice,
same seed 42, same 4 segments, only the cut moved:

| aperture per segment | 1 | 2 | 3 | 4 | mean |
|---|---|---|---|---|---|
| `--cut clock` | 0.0824 | 0.0999 | **0.0007** | 0.0639 | 0.0617 |
| `--cut silence` | 0.0889 | 0.0980 | 0.1172 | 0.0915 | **0.0989** |

Segment 3's boundary was the loudest of the three (2.0 × mean RMS at the cut
against 1.6 and 2.4). Forcing a closed mouth there did not produce a small
error — it dropped the whole segment into the photograph fixed point at 0.0007.
Articulation across the rest of the clip fell with it: mid-segment aperture s.d.
0.0607 for the clock cut against 0.0854 for the silence cut.

Waveform correlation is identical (0.9682 both), which is the point — `audio r`
cannot see this. Only aperture can.

So the tail anchor is not free after all; it is free *only when the cut lands
where the mouth was going to be closed anyway*. Silence cutting is what makes
`--tail poster` safe.

Measured on 24.95 s where the clock cuts were deliberately phase-shifted to land
mid-vowel (boundary loudness 2.4 / 1.6 / 3.2 against the planner's 0.0 / 0.0 /
0.0). On a clip whose pauses happen to line up with 6.575 s the two plans agree
and there is nothing to win — which is exactly why the first long-form test
looked clean.

### Dropping the tail anchor does not free the cut point

The obvious escape from the above is to keep only the first anchor, so nothing
forces the mouth shut and the cut can land anywhere. It does avoid the freeze
and it costs the identity instead. Same voice, same seed 42, same four
segments; aperture per segment, and the last segment's distance from the poster:

| | `--tail poster` | `--tail none` |
|---|---|---|
| `--cut clock` | 0.0824 0.0999 **0.0007** 0.0639 — mean 0.0617, drift 4.99 | 0.0600 0.0834 0.0825 0.0723 — mean 0.0746, drift **23.91** |
| `--cut silence` | 0.0889 0.0980 0.1172 0.0915 — mean **0.0989**, drift 5.23 | 0.0837 0.0942 0.0942 0.0951 — mean 0.0918, drift **26.69** |

Read the corners. `tail=none` trades a fixable problem for an unfixable one: it
buys back articulation at a clock cut (0.0617 → 0.0746, no frozen segment) and
the face walks away, 5 → 24. And it is not even the best articulation — with the
cut in the right place, `tail=poster` is *better* than `tail=none`, 0.0989
against 0.0918, because the poster is a second true reference rather than only a
constraint. That is the same effect the short-clip ladder measured as
`H3_REF2VA_ANCHOR_LAST`.

So the tail anchor is not a cost to be escaped. It is a cost only where the cut
is wrong.

### There is no per-segment text to split

The other worry about cutting anywhere is that a boundary lands mid-word and the
segment's prompt has to be half a sentence. It does not, because the spoken line
in the prompt is inert once the audio is anchored. Four prompts against the same
6.575 s clip, the same reference and three seeds — the correct line, no line at
all, a line truncated mid-word, and an unrelated sentence about cycling in
Taipei:

| prompt | seed 42 | seed 7 | seed 3 | mean |
|---|---|---|---|---|
| line + direction | 0.1018 | 0.0927 | 0.0989 | 0.0978 |
| direction only | 0.0955 | 0.0961 | 0.0969 | 0.0962 |
| half a line | 0.0824 | 0.1057 | 0.0916 | 0.0932 |
| wrong line | 0.0859 | 0.0928 | 0.1036 | 0.0941 |

The spread between the four prompts (s.d. of the means, 0.0021) is **a third of
the spread within one prompt across seeds** (0.0065). `audio r` is 0.970 for all
twelve takes to three decimals, and the subtitle rate is 0.0% for all of them.
An unrelated sentence produces the same mouth as the correct one.

The audio is the script: the text does not change *what* the mouth says.

**Correction, measured later the same night: the text changes *whether the
mouth moves at all* on a hard slice.** The twelve takes above were on one easy
6.6-second clip, where nothing freezes either way, so there was nothing for the
line to rescue. On a slice that freezes readily — segment 7 of the Total Swiss
narration, 141 frames — at the same 384×512:

| prompt | seeds | talking | frozen (aperture < 0.001) |
|---|---|---|---|
| line + direction | 5 | **3** (0.079, 0.064, 0.068) | 2 |
| direction only | 6 | 0 | **6** |

And at 480×640 across five segments: with the line, 12 takes and 0 freezes;
without it, 15 takes and 7 freezes. The spoken line is not a script — the mouth
still follows the audio — it is a *stabiliser* that keeps the trajectory out of
the photograph fixed point. Its cost is that on a larger canvas the picture may
render it as a caption, which the redo picker now discards.

**And it has to be short.** Same hard slice, same six seeds, four prompts:

| line in the prompt | talking | frozen |
|---|---|---|
| none | 0 | 6 |
| the exact 35-character transcript of the slice | 0 | 6 |
| "Prevention comes first." — English, not the spoken language | 1 | 4 |
| 「預防。」— 2 characters | 2 | 3 |
| 「科技始於人性。」— 7 characters, generic | **3** | 2 |
| 「健康最重要的就是預防。」— 11 characters, generic | **3** | 2 |

The two short lines produce the *same* seeds talking (7, 11, 13) and the same
seeds frozen (3, 17): the outcome is seed × "a short line is present", and the
content of the line does not enter. The transcript itself — the most
"correct" text — behaves exactly like no text. The mechanism is not
understood, but its shape is: a *short* line in the *spoken* language. Two
characters is weaker than seven; English barely registers; the full transcript
is as good as nothing. The rule: a short generic line in the spoken language,
never the transcript, never nothing. The same string still serves every
segment, so nothing about segmentation changes — only what goes in the string.

### Segment lengths must be legal

`legal_frames(n) = 5 + max(1,(n-5)//17)*17`, and each slice's audio must be
`round(frames·40/24)/40` seconds exactly. Plan with **floor plus a shorter legal
tail segment**, not `ceil` — ceil leaves a 0.1 s last slice and h3 refuses a
reference clip under 2 s. (The silence planner sidesteps this: it may pad the
last slice by up to one short segment, at 0.8 cost units per second, and picks
the padding as part of the same shortest path.)

Slicing needs `-ss` **before** `-i`. As an output option it only discards
decoded frames and leaves the original timestamps, so `apad=whole_dur` believes
the stream is already long enough and the last slice comes out short.

### Two ways the join destroys the soundtrack

`ffmpeg -c copy` concat is the obvious assembly and it took waveform correlation
from **0.9704 per segment to 0.0040 for the join**. Each segment's AAC stream
carries its own encoder priming delay; four stack into ~130 ms, and the best
single lag only recovers to 0.23 because the error accumulates rather than
offsetting.

Underneath sat a second drift that would have survived that fix: h3 gives 158
frames 263 audio latent frames — 6.575 s — while 158 frames at 24 fps is 6.5833
s. Every segment's video runs **8.3 ms longer than the audio it was generated
against**. Four segments is 33 ms; twenty is 166 ms and audible.

Both go away by joining **video only**, rescaling timestamps so each segment
lasts exactly its audio span (158/6.575 = 24.03 fps — 24 was the
approximation), and laying the **original source audio** over the result:

```sh
ffmpeg -y -f concat -safe 0 -i list.txt -an -c copy video_only.mp4
ffmpeg -y -itsscale 0.998734 -i video_only.mp4 -i voice.wav \
  -map 0:v -map 1:a -c:v copy -t "$AUDIO_SECONDS" \
  -af "pan=mono|c0=0.5*c0+0.5*c1,highpass=f=60" \
  -c:a aac -b:a 128k -ac 1 -ar 32000 joined.mp4
```

Full-length correlation after the corrected join: **0.9735** — better than any
single segment, because the deliverable now carries the source audio rather than
a VAE round trip of it.

### Driver note

Never parse h3's stdout. It is block-buffered through a pipe, so a finished
segment sits on disk while the driver waits forever. `flat2v_long.py` polls the
filesystem.

## Rebinding the prepared DiT to a new prompt

The prepared DiT used to be keyed on the prompt, so every new prompt paid the
transformer core and the AdaLN precompute again — about 10 s of a 39 s run, for
weights that had not changed. They do not need to.

`h3_dit_schedule_precompute` takes weights, gpu and sigmas and **no text at
all**: the modulation is purely timestep-driven. The block weights obviously do
not care what was said either. What a new prompt really changes is the token
count, and with it the sequence length and every buffer sized by it — RoPE
tables, row maps, activations, the packed condition rows.

So the cache is now keyed twice. `h3_model_key` covers what a prompt cannot
touch — weight path, sigmas spelled out in full (because `H3_SIGMA_BASE` can
change them without changing `--steps`), render size, the int8 and slow flags,
and whether the sequence clears 128 rows, which is what selects the int8
attention paths. `h3_dit_rebind` then releases only the layout-sized state and
rebuilds it. The frame count is deliberately **not** in the model key: every
buffer sized by it is rebuilt anyway, and leaving it out is what lets long-form
segments of different legal lengths share one prepared DiT.

Rebind refuses, and the caller falls back to a full load, if the new layout
changes whether there is a visual or an audio condition — the AdaLN schedule is
precomputed for that answer.

| | before | after |
|---|---|---|
| T2VA, four different prompts, resident | 38.2–40.7 s | **34.1–35.5 s** |
| long form, 4 segments of 3 legal lengths | 216.7 s | **197.5 s** |

**Correctness.** T2VA is byte-deterministic, so the proof there is exact: three
prompts rebound onto one prepared DiT produced output with **the same md5** as
three separate full loads, 4/4. The FL2VA path is not byte-deterministic — the
same command twice differs even with rebind disabled and no rebind in play — so
it was graded instead, three replicates each way behind an `H3_NO_REBIND`
kill-switch:

> **Update (2026-09-25):** both statements were prompt-dependent. The Qwen text
> encoder's causal-attention kernel (`h3_gqa_causal_bf16`) reused its reduction
> buffer for the softmax sum before every SIMD group had read the maximum, so
> any prompt longer than 32 tokens got a wrong, run-to-run-varying embedding
> for tokens 32 and up; short prompts were exact. The video-VAE encoder's group
> norm had the same missing barrier. With both fixed, a 43-token T2VA prompt
> and an FL2VA run are byte-identical across runs.

| | n | mean aperture | s.d. |
|---|---|---|---|
| rebind off | 3 | 0.1012 | 0.0031 |
| rebind on | 3 | 0.0989 | 0.0021 |

Between modes 0.0023, within a mode 0.0026. A single sample each had put the gap
at 0.0066, right on the noise line and looking like a real regression; it was
not, and one replicate would not have told the difference.

## T2VA: the third checkpoint

MiniMax publish three transformer directories, but **only two sets of weights**.
`transformer/` at the repo root — the base text-to-audio-video model, and the
parent of every FastVideo distillation — is byte-identical to
`FL2VA/transformer/`. Nine tensors sampled by HTTP range request across blocks
0, 25 and 49 plus three singletons: **max|diff| 0 on all nine**. The 638 vs 535
tensor count is naming alone (diffusers splits qkv three ways, 50×2=100, plus
2×2 in the token refiner, minus the native `rope.inv_freq`: 535+100+4−1=638).

So FL2VA and T2VA are one network under two names, told apart only by what you
feed it — first and last frames, or nothing. **Ref2VA is the one genuinely
separate fine-tune.** That is why h3.c needed no new code path: `h3_dit_load_t2va`
already served prompt-only runs, `h3_audio_vae_decode` already ran, the waveform
was already muxed. And it is why the audio anchor was never teaching a model
something foreign — this network always generated a soundtrack, and the anchor
just pins down what it was going to produce anyway.

What *is* different about the two on disk is the acceleration: FL2VA carries
MiniMax's turbo LoRA, T2VA carries FastVideo's DMD2 four-step distillation of
the same base.

```sh
H3_DIT_VARIANT=T2VA \
H3_SIGMA_BASE=0.988131,0.199149,0.027027 \
H3_VAE_INT8_FFN=1 \
./h3 -d ./MiniMax-H3-turbo-int8 -p "<scene description>" \
  --width 384 --height 512 --frames 158 --steps 3 \
  --use-int8-row-fc2 -o out.mp4
```

**38–41 s** for 6.6 s of 384×512 video *and its soundtrack*, from nothing but a
sentence. The bundle shares its tokenizer, text encoder and VAEs with the other
two — FastVideo's text encoder is byte-identical to MiniMax's, 1058 tensors and
the same 66,714,780,128 bytes, so the int4 one already on disk serves all three.

### The spoken script has to fill the clip, or the model writes its own

*Superseded in part by [T2VA_TIMING.md](T2VA_TIMING.md), which measures what a
staged prompt does: the clip only has to be filled when the prompt gives the
model nothing else to do with the time. With a beat structure a short line is
placed rather than padded, and the silence is real.*

For T2VA the prompt *is* the script, so its length is a duration, not a style
choice. h3 speaks Mandarin at roughly **4 characters a second**, so a 10.125 s
clip wants about 40 characters. Give it 20 and the model does not slow down or
leave a pause — it invents the rest. A 20-character line over 243 frames came
back as "那煎炸的藕紫白是別人背的從最後煎的還越好吃…" for six seconds and only
then reached the line that was actually asked for; whisper against the script
scores the first two thirds as pure invention. The same shot with a
39-character line is correct word for word from the third character on.

This is the one place where FL2VA is categorically safer than T2VA: with the
soundtrack supplied, length is whatever the wav is, and the prompt's job shrinks
to the short generic stabiliser of the previous section. Measured on the same
10.125 s clip: T2VA 3 steps 74.9 s, T2VA 6 steps 117.2 s, FL2VA 3 steps 84.9 s —
FL2VA's extra 10 s buys two reference images and an anchored mouth.

**The cheap-layer flags destroy speech before they touch the picture.**
`--core-reuse 4 --layers 45` cut the same clip's denoise from 43.7 s to 25.9 s,
a real 41%, and the picture survived — but the soundtrack came out as
「天使天使天使…」 repeated to the end of the clip. Grade audio, not just frames,
before trusting any of those knobs.

### The DMD student is the wrong accelerator for FLAT2V

Since FL2VA and T2VA are the same base, the only thing separating them on disk
is how they were accelerated — MiniMax's turbo LoRA against FastVideo's DMD2
four-step distillation. So the DMD student can be dropped straight into the
FLAT2V recipe. It should not be: three seeds each, same anchor, same references,
same 3 forwards.

| | aperture (42/7/3) | mean | lip-sync r | anchor0 | head |
|---|---|---|---|---|---|
| FL2VA turbo + linear (shipped) | 0.0898 0.0965 0.1000 | 0.0954 | **0.361** | 3.70 | **6.71** |
| T2VA DMD + linear | 0.1069 0.1113 0.1048 | **0.1077** | 0.308 | 3.55 | 7.10 |
| T2VA DMD + its own clock | 0.0989 0.0958 0.1034 | 0.0994 | 0.284 | **3.47** | 8.43 |

Lip-sync is what this task is for, and the turbo LoRA wins it by 0.05–0.08 —
well outside the spread across seeds — with the steadiest head as well.

**The DMD student gets worse on its own schedule, not better.** Giving it the
999/749/500/250 clock it was distilled for costs aperture (0.1077 → 0.0994),
lip-sync (0.308 → 0.284) and head (7.10 → 8.43), all three moving together.
Those four timesteps were distilled for *unconditional* text-to-audio-video,
where no anchor intervenes. Few-step distillation buys its speed by compressing
the intermediate steps away, and the audio anchor is exactly what runs *in* the
intermediate steps — it writes the reference onto the trajectory after every
Euler step, so fewer, longer strides mean fewer chances to correct. The linear
grid takes more even steps and hands the anchor more of them.

Note also that the DMD student has the **highest aperture and the worst
lip-sync**. Aperture separates a talking take from a photograph; it cannot tell
whether the mouth matches the voice. This is the first configuration measured
here where the two metrics disagree, and the direction of the disagreement is
the argument for keeping both.

### Converting the diffusers layout

`tools/convert_diffusers_dit.py`. The base transformer and everything distilled
from it ship in the diffusers port — `transformer_blocks.N`, separate
`to_q`/`to_k`/`to_v`, `ff.net.0.proj` — while h3.c reads MiniMax's own spelling.
Same architecture, same shapes, different names, and **two things that are not
just names**:

| | |
|---|---|
| **fused QKV is per-head interleaved** | row block `h*384 … h*384+384` is head *h*'s q, then k, then v — not `[all_q; all_k; all_v]` |
| **the SwiGLU halves of `fc1` are swapped** | `ff.net.0.proj`'s top half is `mlp.fc1`'s bottom half |

Both were found without generating a single frame, and that is the point.
MiniMax ship the *same* Ref2VA weights twice — `transformer_ref/` in diffusers
naming, `Ref2VA/transformer/` natively — so the two spellings can be diffed
against each other tensor by tensor over HTTP range requests, a few hundred rows
at a time, with no 70 GB download. Twenty tensors matched byte-for-byte; two did
not, and those two were the bugs.

Two smaller differences: the loader is strict about dtype and wants F32 for
thirteen tensors — the patch projections, the time embedder, the output heads —
where the diffusers checkpoints store everything BF16; and `rope.inv_freq` is a
stored tensor natively and a computed constant in the diffusers port. That is
the whole dependency on a native bundle, so it lives in
`tools/native_layout/h3_dit_native.json` — **23 KB instead of 48 GB**. Verified
identical to what the bundle yields: same 535 dtypes, rope difference 0.0.
`--reference <bundle>` regenerates it if MiniMax ever change the layout.

**Why this had to be checked against weights and not against output.** With the
QKV wrong and `fc1` right, the video was pure colour static — obvious. With both
wrong, the video *still looked like a scene* and only the audio was visibly
broken. Residual paths keep producing something structured no matter how badly
q, k and v are scrambled, so "the picture looks plausible" is not evidence that
the weights are right.

### The distilled schedule

`H3_SIGMA_BASE` takes a descending list of base sigmas and replaces h3's linear
grid, keeping the per-modality shift (12.0 video, 3.0 audio — the two
`scheduler_config.json` files confirm both). FastVideo quote their DMD steps as
**999/749/500/250**, and those are *shifted video-clock* values: inverted through
the video shift they give the base list above. Read as base sigmas instead, the
last video step falls from 0.80 straight to 0, and the audio from 0.50 — the
audio never converges.

### Measured

| | time | notes |
|---|---|---|
| bf16, 4 forwards | 61.1 s | |
| int8, 4 forwards | **44.1 s** | byte-identical output, same md5 |
| int8, 3 forwards | **38–41 s** | no visible difference |
| int8, 2 forwards | 34.4 s | visibly soft; rejected |

`tools/quantize_h3_int8.py` is a pure load-time win here: h3.c quantises those
four projections at load anyway, so pre-quantising produces the *same bytes* out
and only skips the work. 66.3 GB → 47.0 GB on disk.

Where a 3-forward run goes: **denoise 34%, video VAE load 26%, transformer core
17%, text encoder 10%, AdaLN precompute 10%.** Only a third is the model. In a
resident process the video VAE and the prepared DiT both cache — the same prompt
again costs 30 s instead of 39 — but the prepared DiT is keyed on the prompt, so
a *new* prompt pays the 10 s of transformer core and AdaLN again.

That 10 s is recoverable in principle: `h3_dit_schedule_precompute` takes
weights, gpu and sigmas and **no text at all**, so the AdaLN schedule is purely
timestep-driven. What blocks it is the layout — text rows are the real token
count, so a different-length prompt changes the sequence length and every
RoPE-sized buffer with it.

### VSA

The checkpoint FastVideo recommend carries an extra `attn.to_gate_compress`
[7168, 5376] per block — 50 tensors that only their sparse-attention kernel
consumes, and that neither base H3 nor the dense variant has. The converter
drops them with a count. Use `…-Dense-DataFree` instead: 638 tensors, the same
set as the base, `requires_vsa: false`.

## Production: a 96-second brand film, end to end

Built for 八馬國際 Total Swiss on the structure of their own event film — title
card, atmosphere, theme card, the founder speaking, concept b-roll, close, end
card. Everything moving is H3: FLAT2V for the founder, T2VA for the b-roll.
The narration is Qwen3-TTS cloned from his voice. Cards are drawn. 1080p24.

What the reference *provides* is not what it seems to provide, and three
checks earned their keep before a single frame was generated.

**The reference's audio is not his voice alone.** The founder's talking points
sit at 1:27–3:00 of the source — but a speaker embedding (resemblyzer) against
his on-camera close-up splits the window cleanly: 1:27–1:41 is another speaker
quoting him (similarity 0.55–0.72), 1:41 onward is him (0.80–0.88). The first
fourteen seconds would have been lip-synced to the wrong man. Under every voice
there is also a music bed; demucs (`htdemucs`, two stems) lifts it, and only
then does the silence planner find pauses to cut in — quiet frames go from 1%
to 29% of the track.

**Real recordings and TTS round-trip the audio VAE at 0.93–0.95, not 0.97.**
The 0.95 line for AUDIO LOST was calibrated on a soundtrack h3 had itself
produced, which the VAE reproduces almost perfectly. Any real input lands
lower with the mouth plainly driven, so the line now sits at 0.90.

**One link in a long chain drops into the photograph fixed point on its own.**
Eleven silence-cut segments at seed 42: two came out with aperture 0.0007 —
mouth shut for the whole segment — while every neighbour talked. The run does
not need repeating; the link does. `flat2v_long.py WORK redo --segments 7,10
--seeds 7,3,11` regenerates just those, keeps the best aperture of the
candidates, and rejoins. The next segment's first anchor was taken from the old
version, but with the poster as tail anchor every version ends within
reproduction error of the same frame, so the seam holds without cascading.
Seed 3 lifted segment 7 from 0.0007 to 0.0986; seed 7 lifted segment 10 from
0.0010 to 0.0878.

**The narration is the timeline.** The voice is one continuous 68 s take; the
picture cuts between the talking head and b-roll on top of it, keyed to what he
is saying — the ECG under 「會碰到什麼樣的挑戰」, the digital twin under 「拍幾張
你的照片，錄下你的聲音」, the chip under 「晶片的解讀」. The 384×512 portrait sits
on a blurred copy of itself to fill 16:9. h3's own audio is dropped from every
talking-head window and the clean narration laid over the whole span, the same
reasoning as the long-form join.

**B-roll at 640×384 holds for concept shots and fails for structured rooms.**
Chip macro, neurons, ECG, the glowing figure, Earth, a conference hall — usable
at the first or second seed. A cleanroom, a wet lab, "dividing cells" —
collapsed into texture at both seeds. 240 tokens a frame is enough for a
subject on a soft ground and not for a room full of edges; the same canvas
floor the face found, met from the other side.

Lower the bar, not the standard: TTS voice similarity could not be verified by
machine here — resemblyzer scores the clone 0.854 against him and *two
different men* 0.844 on this audio — so the voice was sent to the person who
knows it, with the real recording beside it, before anything was built on it.

**The clone speaks the reference text it was not given audio for.** Qwen3-TTS
voice cloning takes a reference clip and its transcript, and treats the pair as
a prefix it is continuing. When the transcript runs past the clip — here a
15.5 s window cut at 「因為目標是非常清楚的」 but transcribed through
「，就是這個晶片，就是引導AI。」 — the model first says the unsaid remainder, then
the requested text. Every paragraph of the second narration opened with
「就是這個晶片，就是引導AI」, 2.5 s each, and the track came out 21 s longer than
the first for the same script. Nothing in the generation reports it. Two
checks catch it: the track's length against the first clone of the same script
(1.31× is not a speed setting), and an ASR pass (faster-whisper small, CPU)
over the result, sentence by sentence against the script — which also gives
the sentence timings the picture plan is keyed to. Transcribe the reference
window with the same tool and hand the clone *that* text, trimmed to the last
word actually inside the clip.

**The bigger canvas renders the prompt.** Moving the talking head from 384×512
to 480×640 made it visibly sharper — and five of eleven segments came back with
「健康最重要的就是預防」 burned in as a caption. That string was the `--line` in the
prompt. The 384 block, same prompt, same poster crop, never did this: the extra
tokens are room to draw text, and the prompt hands it the words. The spoken line
was already proven inert for the mouth (§ *There is no per-segment text to
split*), so it had no business being in the prompt at all; the direction alone
is the prompt now.

Two tool fixes came out of it. `subtitle_rate.py` lit up 100% of every 480×640
frame — a white lab coat next to a dark tie passes the colour stage across the
whole lower band — and now asks how often a row *switches* between text-like
and not: glyphs flip dozens of times across a row, cloth once or twice. And
`redo` chose by aperture alone, which cannot see a caption, so it chose
captioned takes over clean ones. It now discards any candidate over 5%
captioned frames before comparing mouths.

**And then the line turned out not to be inert after all — at this canvas.**
Dropping it fixed the captions outright (0% on fifteen takes) and *seven of
those fifteen froze into photographs*. Putting it back: twelve takes, zero
freezes, five captioned. The earlier "inert" result was three seeds of one
6.6-second take at 384×512, where nothing froze either way; it was true there
and does not carry. At 480×640 the spoken line is doing two things at once —
holding the mouth open and offering itself as a caption — and the right move is
to keep it and let the picker discard the captioned takes, not to remove it and
lose the articulation.

Segment 7 is the case that shows the trade in one place: every take with the
line was captioned, every take without it was frozen or nearly so.

---

## A resident h3 is worth about ten seconds a clip

Every driver in this repo has spawned its own `h3 -p ...` per clip. Each one
starts, mmaps the weights, loads the tokenizer and text encoder, builds the
prepared DiT and the video decoder, denoises, and then frees all of it so the
next clip can do it again. `tools/h3_worker.py` keeps one process alive instead
and drives its REPL, which h3 already designed for this: a prompt change
**rebinds** a cached DiT rather than reloading it, and the video decoder and the
text embeddings survive alongside it (`!cache` reports all three).

Measured on the M5 Max, T2VA, 320×576, 243 frames (10.125 s), 3 steps,
`H3_VAE_INT8_FFN=1 --use-int8-row-fc2`, four prompts each rendered twice back to
back — warm worker first, then a fresh process — so thermal drift lands on both
halves of every pair:

| pair | resident worker | one process per clip | saved |
| :--- | ---: | ---: | ---: |
| 0 | 53.0 s | 72.1 s | +19.1 s |
| 1 | 55.7 s | 66.5 s | +10.9 s |
| 2 | 55.2 s | 66.4 s | +11.1 s |
| 3 | 65.7 s | 67.0 s | +1.3 s |
| **mean** | **57.4 s** | **68.0 s** | **+10.6 s (1.185×)** |

The mean lands exactly on the 1.18× predicted from the profile, but pair 3 is
the honest caveat: this machine's run-to-run spread on identical settings is as
large as the effect, so a single pair proves nothing and only the mean does. An
earlier attempt that ran the two halves as separate blocks instead of pairs read
1.10×, which is the same result seen through the noise.

The clean measurement of the fixed cost is a small clip, where denoising is too
short to hide it: 192×128, 22 frames, 2 steps — **22.1 s cold, 8.3 s warm**. The
worker removes 13.8 s of load and setup; on a ten-second clip that is ~15-19% of
the wall clock, and on KaedeStudio's six-second dialogue takes it is more.

Ref2VA goes through it too, which is the case KaedeStudio actually renders: a
3.04 s shot at 320×576, turbo 4 steps, one `--ref-image` and one `--ref-audio`,
**29.7 s cold and 20.8 s warm**. The fixed cost does not shrink with the clip,
so the shorter the take the more of it the worker gives back — 30% here. The
ordered references are cleared and re-sent per job (`!refs clear` first), and a
job that sends none renders clean, which is the failure mode worth guarding:
a reference left over from the previous caller's shot would be invisible in the
logs and obvious only in the picture.

### What a worker cannot change about itself

`H3_DIT_VARIANT` is read when the DiT path is resolved and `H3_VAE_INT8_FFN`
when the VAE loads, and both results are then cached under keys that do not
mention them. A process that has loaded T2VA can never be asked for FL2VA, and
one that started without the int8 VAE flag will decode at 69 s instead of 17 s
for as long as it lives. Those knobs are therefore the *profile*: a job asking
for a different one stops the child and starts another. Everything else — size,
frames, steps, seed, reuse, layers, core reuse, token reduction, references,
frame anchors — is a REPL command and changes per job.

### Protocol notes

* h3's stdout is the transcript and stderr is the progress bar. A **failed**
  generation prints nothing at all to stdout: the error goes to stderr and the
  REPL loops. So every job is followed by `!cache`, whose reply line is the
  fence — whatever arrived before it is this job's entire output, and if no
  `Done -> ` came with it, the job failed. The fence doubles as the residency
  check, which is how the table above was verified rather than assumed.
* The two streams are read by two threads and the failure reaches stderr just
  as the fence reaches stdout, so reading the diagnostics needs a moment's
  grace or the caller is told "no diagnostics" for every real failure.
* `h3_cli.c` now line-buffers a **piped** stdout. libc would otherwise give it
  a 4 KiB block buffer and hold the `Done ->` line until some later generation
  happened to fill it; a terminal was already line-buffered, so nothing changes
  interactively. Without this the worker hangs on every job.

### A bug found on the way: 22 frames, int8 VAE, no REPL

`h3 -p ... --frames 22` with `H3_VAE_INT8_FFN=1` fails at load with

    h3: video VAE MLP weight cast: cast input tensor is absent or too small

39, 56, 90 and 243 frames are all fine, the same 22-frame clip is fine without
the int8 VAE flag, and — the useful half — it is fine at 22 frames **inside the
REPL**, where the decoder cache is enabled. So the fault is in the uncached
single-chunk decoder path, 22 frames being the first chunk on its own. Nothing
in production asks for a 0.92-second clip, so this is recorded rather than
fixed; the worker never takes that path.

---

## The video VAE decode, and four hypotheses that died on the way

The decode had never been optimised, and the obvious story was that it was
dispatch-bound: 22,648 dispatches for one ten-second clip against the DiT's
1,314. That story was wrong, and so were the next three.

### The measurement first

M5 Max, T2VA, 320×576, 243 frames, 3 steps, `H3_VAE_INT8_FFN=1
--use-int8-row-fc2`, no resident worker. `H3_SKIP_ATTN=1` gives the
attention share of each stage by subtraction:

| stage | seconds | note |
| :--- | ---: | :--- |
| text encode | 3.5 | |
| DiT load | 9.1 | the resident worker removes this |
| DiT denoise — attention | 18.8 | 55% of the denoise |
| DiT denoise — everything else | 15.3 | |
| video VAE decode | 10.1 | 8.5 s of it GPU |
| audio VAE + mux | 0.5 | |

Attention in the DiT is the largest single item in the whole pipeline. The
video VAE is second.

### Four things that looked like wins and were not

**One tile instead of two.** `configured_tile_pixels` splits a 320×576 frame
into two 320-pixel tiles with 64 px of overlap, so 11% of the rows are decoded
twice; raising the `H3_VAE_TILE_PIXELS` ceiling to cover the frame in one tile
halves the dispatch count. It was **slower**: 10.27 s against 9.75 s. Attention
is quadratic in the tile's sequence, and one 5,045-row tile does 62% more of it
than two 2,805-row tiles — almost exactly cancelling the overlap the tiling
wastes. The tiling is already at its optimum and the dispatch count was never
the problem.

**Overlapping the CPU with the GPU.** The decoder's profile line shows ~1.4 s
of wall that is neither GPU wait nor command encoding, which reads like CPU
work with the GPU idle and argues for double-buffering the tiles. Timing the
four phases says otherwise: **extract 0.065 s, upload 0.003 s, run 7.6 s,
unpack 0.082 s, stitch 0.005 s**. The CPU around the loop costs 0.15 s in
total; the missing 1.4 s is the per-call weight load and int8 prep, which is
what the resident worker already removes. A second set of 16 GiB activations
would buy nothing.

**Routing the VAE's BF16 linears onto the NAX kernels.** `h3_gpu_linear_bf16`
takes the TensorOps path only for shapes `naxShape` lists — under the default
`H3_NAX=qkv-attn` that is the two DiT shapes — and only when the call carries
no bias. The VAE's QKV and attention-output projections fail both tests and
land on MPSGraph, which is what `linear=1022` counts in the profile. A first
benchmark said MPSGraph was 20% behind, so this looked like free money. It was
a measurement bug: the benchmark submitted one command buffer per call, and
that round trip is ~0.25 ms against a 1.6 ms matmul. Batching the calls into
one command buffer the way a real block does gives **MPSGraph 59.7–63.2
TFLOP/s against the NAX kernel's 60.1–63.8** — a wash. MPSGraph is already at
the BF16 ceiling for these shapes. (The same bug had inflated every number in
the first glue benchmark by 2–4×; both files now batch.)

**MLX steel attention.** Measured through the pipeline, `H3_STEEL_ATTN=1`
looked 11–18% slower on the DiT — four runs, consistently. It is not: timed on
its own, alternating in one process, steel and MPSGraph are **184 vs 179 ms and
170 vs 174 ms** at the DiT's 14282×56×128, and equal at the VAE's
2805×32×64. The pipeline difference was thermal drift, and the steel runs kept
landing second in each pair. KaedeStudio's `h3LocalSteelAttention` default is
fine either way. Attention runs at 32–34 TFLOP/s in both, about half the 65
TFLOP/s the BF16 matmul kernels reach, and that is structural: QK^T reduces
over D=128 and PV over the K tile, and the matrix units need a deep reduction
(see *bench_qk*).

### What actually worked: the RoPE kernel and eight casts

`h3_video_qkv_rope_f32` gave every one of the head_dim threads in a (row, head)
its own copy of the two RMS reductions, so each lane walked the same 2×64 span
— 64× more loads than the data needs. It was the slowest thing in a block that
is otherwise matmul. And because it was F32-only, the BF16 QKV was widened
before it and Q, K and V narrowed straight after: four casts a block for values
that were BF16 on both sides.

One kernel fixes both. `h3_video_qkv_rope_bf16` reads and writes BF16 and
reduces once per (row, head) across its threadgroup's lanes:

| per block, 2805 rows | before | after |
| :--- | ---: | ---: |
| RoPE | 0.606 ms | 0.153 ms |
| QKV cast back (3× wide) | 0.188 ms | — |
| Q, K, V casts | 0.198 ms | — |
| **total** | **0.992 ms** | **0.153 ms** |

**Which half of that was BF16?** Almost none of it. Running the same kernel
three ways separates the dtype from the algorithm:

| RoPE variant, per block | ms |
| :--- | ---: |
| F32 in/out, per-lane reduction (the old kernel) | 0.606 |
| **BF16** in/out, per-lane reduction | 0.563 |
| **BF16** in/out, threadgroup reduction (shipped) | 0.153 |

BF16 on its own is worth **7%**. The reduction is worth **3.7×**. The kernel
was never bandwidth-bound — its 64× redundant reads all hit cache, so halving
the element width halves nothing. Of the 0.839 ms a block actually saved,
0.410 ms is the reduction, 0.386 ms is the four deleted casts, and 0.043 ms is
BF16 inside the kernel.

That is the general shape of it here: **BF16 buys bytes, and bytes only pay
where bytes are genuinely being hauled.** The casts were 100% haulage, so
deleting them paid in full. `scale_add` runs at 991 GB/s and the casts at
424–550 GB/s — those are bandwidth-bound and a narrower type helps them
directly. The RoPE kernel managed 122–227 GB/s, which is the signature of
something limited by issue rate rather than memory, and it did not care.

The other four casts went the same way: `h3_rms_norm_f32_to_bf16` normalises
straight into the BF16 the projection wants (and caches the row in threadgroup
memory, so it reads device memory once instead of twice — 103 MB a call down to
34 MB), and `h3_scale_add_bf16_branch` lets the residual read the BF16 branch
instead of widening it into scratch first. The residual stream itself stays
F32: 36 blocks of accumulation is where the extra mantissa earns its bandwidth.

| | dispatches | GPU | wall |
| :--- | ---: | ---: | ---: |
| before | 19,596 | 8.475 s | 10.10 s |
| + BF16 RoPE | 15,564 | 7.571 s | 9.25 s |
| + the other four casts | 11,532 | **7.238 s** | **8.87 s** |

**1.17× on the decode**, and the same code serves the resident worker's decoder
because both paths share `run_block`.

On numerics: removing the four casts around the residual and the norms is
**bit-identical** — the same clip decodes to `PSNR = inf`. The RoPE change is
not, and the reason is the reduction rather than the BF16: a tree sum and a
per-lane sequential sum of the same 64 squares round differently in the last
bits, which moves the RMS scale. That costs **41.4 dB PSNR** against the old
decode. For scale, swapping the attention kernel between MPSGraph and MLX steel
— two implementations this project treats as interchangeable — costs **19.3
dB**, because that one perturbs the denoise and diffusion amplifies it. The
decode is feed-forward, so 41.4 dB is the drift itself, and the tree sum is the
more accurate of the two summations.

---

## You cannot pick a take at low resolution and re-render it high

This is the one fact that decides the shape of a draft-then-finish pipeline, so
it is worth being blunt about. Same prompt, same seed 42, same 3 steps, same
73 frames — only the canvas changed:

| | |
| :--- | :--- |
| 320×576 | a woman in a lace blouse and a dark apron, bamboo pendant lamps, shelves of boxes behind her |
| 480×864 | a different woman, straight brown hair and a striped shirt, a cake cabinet and a wall menu behind her |

Not a sharper version of the same shot. A different film. The seed indexes a
noise tensor whose *shape* is the latent, so changing the canvas changes the
draw — exactly what the ai-muninn hybrid write-up says in one line: 「換解析度就
換 latent 形狀、換雜訊、換人」.

So "render many cheap takes, pick one, then render the winner properly" does
not work. The winner has to be **upscaled** — the picture you chose is the only
place that picture exists. Real-ESRGAN ×2 on a half-size render is the route
KaedeStudio already has, measured at 402 s → 143 s for a 15 s 1152×640 shot.
The generative alternative (re-noise the draft's latent and refine, the way the
LTX hybrid does at sigma 0.78) would keep the take *and* add detail, but it
needs a second model with a compatible VAE and there is no Metal path for one.

Both takes above also came back captioned — 85% and 92% of frames — which is
the canvas-size caption problem from *Crop to the head, not to the room*
arriving on schedule at 480×864.

## tools/score_takes.py

The three scorers here print tables for a person. A program choosing between N
seeds of one shot needs an answer, so `score_takes.py` runs all three over a
batch and emits one JSON document with a verdict and an order.

Two hard disqualifications, because neither is fixable downstream: a burned-in
subtitle above 5% of sampled frames, and a frozen take. Freeze is mean |delta|
between frames sampled at 6 fps on a forced 128×128 square, calibrated against
a still encoded as video (0.000) and four real takes (5.7–9.7); the floor is
1.0. Survivors are ranked by lipsync z-score when the shot carries dialogue and
by *least* motion when it does not, since these are locked-off cameras and
movement in a silent shot is drift.

The ordering is deliberately not "best score wins": in the first batch it ran
on, the take with the best lipsync z (2.96 against 0.90) was the one with a
caption on 85% of its frames. Disqualify first, rank second.

---

## 字幕偵測器在別的素材上是擲硬幣（2026-09-18）

`subtitle_rate.py` 的幾何判斷是在**一種**素材上調出來的：白袍、頭部特寫、素背景。
拿 EP3 的素材驗，四支有標籤的片，四個答案全錯：

| 片 | 幾何判斷 | 實際 |
|---|---|---|
| 新抽的 s12（手機、手、桌面在下三分之一） | 69% SUBTITLED | 沒有字 |
| `renders/mega/s02`（蘇知行的黃色漢服） | 100% SUBTITLED | 沒有字 |
| `wang_wenchin/v_6cMJDbzSgpY`（下方燒著「只賣一個綠寶幹系」） | 0% 乾淨 | **有字** |
| `wang_wenchin/v_0Vy3kpk_RBI` | 58% SUBTITLED | 沒有字 |

兩個方向都錯，所以調閾值救不了——亮度和 row 的翻轉次數是「文字」的代理變數，
這批素材把代理變數打破了。`--dump` 的紅色遮罩直接指出來：紅的是手機、手、茶杯，
以及**黃色漢服**。白袍那次的修法（要求 row 翻轉夠多次）在黃色那一階完全沒被套用。

這件事以前只是不準，現在會吃掉東西：一鍵成片裡這個 disqualifier 會把一鏡的
**每一條**都淘汰掉，而且畫面上什麼都不會說，那一鏡永遠不會變好。

修法不是再調一次閾值，是讓會讀字的東西去讀：`rate()` 現在把 6 格畫面丟給本機的
視覺模型問「有沒有燒進畫面的字幕」，同樣四支片 4/4。一條 take 要 130 秒生，
問六格畫面幾秒鐘，這個交換不用想。

**而且失敗時不准退回幾何判斷。** `score_takes.py` 用 `fallback=False`：視覺模型
連不上就把 `subtitle_pct` 留成 `None`、在 reasons 裡寫清楚，這一輪不檢查字幕。
這是實際踩到的——app 的 omlx key 沒設，401，退回幾何，三條全淘汰，
log 上只有一句「全部淘汰」。少檢查一項，比丟掉一整輪好。

驗收（EP3 s12，7.0 秒台詞）：修好之後 3 條分別 ★4／★5／★3，選中 seed 245290007，
成片從 100.701 秒變成 104.251 秒（3.75 → 7.30 秒），而且「旁白比畫面長」的名單裡
**少了這一鏡**——管線自己生的對白鏡長度是從語音量出來的，本來就不會蓋出去。

---

## 讓會讀字的東西去讀字，但不准它下判決（2026-09-19）

`jina-ocr-v1`（DeepSeek-OCR 底，3B MoE／570M 活躍，`~/models/jina-ocr-v1`，6.3 GB）
在 MPS 上跑得動，熱機後每格 1.1–1.8 秒。`tools/ocr_worker.py` 照 `h3_worker.py`
的樣子常駐它，不然每次呼叫要付 6.3 GB 的載入。

**它的輸出形狀本身就是答案。** 畫面上沒有字時它不會硬掰，它會改成描述畫面
（英文、常常把整格當一個 region 框起來）；有字時它就把字抄出來：

```
s01  "A single water droplet hanging from a leaf[[0,0,1000,1000]]"
s09  "The image depicts a scene from a film or television show, ..."
w3   "超前一步 / Small Steps / 領先一代 / Big Impact / 2025 Total Swiss 澳門大會"
w8   "# Fit Solution / 人體有70兆細胞細胞或人體健康！ / ## 95.8fm Interview..."
```

`looks_like_transcription()` 就是在分「抄」跟「描述」：有 CJK、有 markdown 結構、
或短到不成句就是抄；整格的 bbox、描述用語、長英文散文就是描述。拿這個專案的
**27 格畫面**測，27 格全分對。

### 但是單格對不代表整支片對

拿四支有標籤的**影片**跑三種方法：

| 片 | 真相 | 幾何 | 視覺是非題 | OCR 判定 |
|---|---|---|---|---|
| 新抽的 s12（手機／手／桌面） | 無 | 有 46% ✗ | 無 ✓ | 無 ✓ |
| 蘇知行黃漢服 | 無 | 有 100% ✗ | 無 ✓ | **有 100% ✗** |
| 實拍・燒著字 | 有 | 無 0% ✗ | 有 ✓ | 有 ✓ |
| 實拍・燒著字 | 有 | 有 69% ✓ | 有 ✓ | 有 ✓ |
| | | **1/4** | **4/4** | **3/4** |

黃漢服那支，OCR 在**每一格**都讀出並不存在的日文「女 おいしい お茶 を 飲みます か」。
這種幻覺是持續的，所以「要兩格才算」那種規則救不了它——幻覺跟真字幕一樣穩定。

### 所以分工是：是非題判決，OCR 解釋

`score_takes.py` 的預設判定仍是視覺模型的是非題。**只有在一條 take 已經被判
有字幕之後**，才去問 OCR「燒的是什麼字」，把字寫進 reasons 和 take 報告。
這一句話的價值在於它告訴你要修哪裡：

```
100% of frames carry a caption：「# 趁前一步 / Small Steps / # 領先一代 /
Big Impact / # 2025 Total Swiss 澳門大會」
```

讀到「白露秋分夜」＝模型在把自己的台詞燒成字幕，要改的是 prompt；
讀到招牌或看板＝是參考圖把字帶進來的，要改的是參考圖。

OCR 也留成一個可選的判定方法（`--ocr`），但預設不是它，理由就是上面那張表。
另外 jina-ocr-v1 是 **CC BY-NC 4.0**，商用要另外談。

### 「OCR 能不能改用 oMLX 跑就好？」——量過，不行（2026-09-19）

方向本身是對的：oMLX 的 VLM engine 認得 `deepseekocr` 與 `deepseekocr_2`，
mlx-vlm 兩個模組都有。卡住的是 processor 不是架構。

1. jina-ocr-v1 的 config 寫 `model_type: deepseek_vl_v2`，那會路由到 SigLIP 塔的
   模組然後炸掉。它的 `vision_config` 是 `clip-l-14-224` + `sam_vit_b`
   （`deeplip_b_l`），那是 DeepSeek-OCR **v1** 的 DeepEncoder——對應 `deepseekocr`。
2. 改成 `deepseekocr` 之後模型**建得起來**，只差 12 個 `mtp_module.*`（FastMTP
   推測頭，mlx-vlm 沒有模這塊）。丟掉它們損失約 2× 的推測解碼，不影響輸出內容。
3. 轉成 MLX 8-bit，**載入 0.5 秒**（PyTorch 路徑是 10 秒）。
4. 然後它對每一張圖都回同一段幻覺文字，而且 detokenise 漏出 `Ġ` 這種 byte-BPE
   標記。直接用 mlx-vlm 呼叫、和經過 oMLX 的 VLM engine，結果一樣——所以不是
   呼叫方式的問題。
5. 原因：`deepseekocr` 是照 DeepSeek-OCR 的 tokenizer 與 processor 寫的
   （vocab 102400），jina 有自己的一套（vocab 129280、`processing_deepseek_ocr.py`）。

要讓它成立得在 mlx-vlm 裡寫一個 jina 形狀的模組，不是改個 config。
轉檔腳本留在 `tools/jina_ocr_to_mlx.py`，下次要做從那裡接手。

順帶一提，常駐 worker 的成本本來就不高：閒置 15 分鐘會自己把模型放掉，而且只有
在一條 take 已經被判有字幕之後才會被叫到。

### Jev 的形狀：把是非題從 logits 讀出來（2026-09-20）

TypeSafe 的 Jev 是「System One Model」：給 state 加具型問題，一次前向回校準機率，
完全不生成。HF 上有 48 個開源重現（`multimodalart/jev-reproductions-tracker`）。
技巧本身不需要別人的專案——Ornith 已經在手上，把畫面 prefill 一次，
然後對「有」「無」兩個 token 取 softmax 就是了。

**21 格標記過的畫面，21 格全對**，用的是現行生產問法：

```
實拍・澳門大會字卡      有   P=0.9999     新抽 s12・手機桌面    無   P=0.0759
實拍・標題卡           有   P=0.9987     黃漢服（OCR 幻覺）    無   P=0.0006
實拍・舞台無字         無   P=0.2942     成片 s12（OCR 幻覺）  無   P=0.0953
```

有字最低 **0.999**、無字最高 **0.294**，間隔 **0.704**。每格 0.15–0.33 秒，
生成式答案是約 2.5 秒。它判對了騙過 OCR 的兩格，也判對了讓生成式答案翻面的兩格。

四支影片層級的比較（同一批片）：

| | geometry | vision（生成） | ocr | **noul（logits）** |
|---|---|---|---|---|
| 正確 | 1/4 | 4/4 | 3/4 | **4/4** |
| 每支秒數 | 1.0 | 2.7 | 13.7 | **1.8** |

**兩件它不做的事，都量過：**

1. **它沒有消除問法的影響。** 同一張圖三種問法，P(有) 最多差 0.986。但那三個是
   *不同的問題*——「有沒有任何文字」對上「畫面下方有沒有字幕」——它們的分歧是
   問了不同的事。**prompt 就是規格**，讀 logits 只讓那個規格的答案變銳利。
2. **它換不了便宜模型。** 同一段程式跑 `gemma-3-12b-it-4bit`：3/21，兩類完全重疊
   （間隔 **−0.089**）。是 Ornith 的中文訓練在做事，不是這個技巧。換模型要重量。

`ocr_worker.py` 現在同時持有讀字的 jina 和做決定的 Ornith，兩個都按需載入、
閒置各自釋放。`score_takes.py --noul` 是預設判定；OCR 仍然只在**判決之後**
負責說出燒進去的是什麼字。

## The mouth can trail the voice — measured, then corrected per take (2026-12-10)

The soundtrack is not the problem. On 72 takes the audio h3 decodes from the anchored latent cross-correlates with
`voice_fitted.wav` at **0 ms** offset (r 0.99), so remuxing the exact voice changes nothing about timing. The lag
is in the picture: the generated mouth runs behind the voice by a different amount per take.

Same photo (two people, 576×768 whole picture), same voice 「幹！我他媽的也太帥了！」, seeds 1/2/3, lag in frames
at 24 fps (positive = mouth after voice), `tools/avsync.py` on the raw take:

| setup | s1 | s2 | s3 |
|---|---|---|---|
| pi2 (h3talk auto) | 4 | 6 | 5 |
| pi4 | 4 | 6 | 6 |
| turbo | 2 | 4 | 2 |
| pi2, head crop of the speaker only (384×512) | 9 | 8 | (unreliable) |
| pi2, 400 ms of silence before the voice | in sync on the first word, then the model fills the pause and starts the second phrase 12 frames early | | |

What this says:
- The pi-H3 adapter path lags more than turbo (pi2 ≈ pi4 ≈ 5, turbo ≈ 3); the step count is not it.
  The September turbo takes on the Wang poster (head crop, both ends pinned, voice starting a frame late) sit at 0.
- The second face in frame is not it: cropping to the speaker alone made it worse, not better.
- A voice that starts at frame 0 cannot be met — frame 0 is the pinned still with the mouth closed — and the first
  word peaks 4-5 frames late. A lead-in of silence fixes that word but not the take, because the model does not
  respect pauses: it talks through them.
- On an 11.5 s take the lag holds for the whole clip but wobbles window to window (+4..+12 frames per 2 s window), so
  it is a loose coupling, not a fixed delay. One global shift fixes most of it; nothing fixes all of it.

So h3talk now measures every take after mux/refine and delays the voice by the measured lag (sub-frame, `adelay`,
last frame cloned to keep the tail): `tools/avsync.py`, step 8 of h3talk, `--no-sync` to skip. The face that talks
is the one whose lip aperture moves most, so a silent second person is ignored. It only corrects when the best lag
is ≥ 1 frame, r ≥ 0.25 and at least 0.04 better than leaving it alone; after correction the measured lag is 0 ± 0.3.

**Follow-up: a lead-in of silence fixes most of it.** The 11.5 s line (「大師，AI 連續劇開拍啦！…」), same photo,
576×768, pi2, seeds 1/2/3, with and without 0.3 s of silence put before the voice:

| | s1 | s2 | s3 |
|---|---|---|---|
| voice at frame 0 — global lag | 6 | 6 | 10 |
| 0.3 s lead — global lag | **2** | **1** | **3** |
| voice at frame 0 — per 2 s window | +7 +9 +12 +11 +5 +5 +5 +6 +5 +4 | +7 +10 +11 +11 +6 +6 +4 +9 +6 −2 | +2 +9 +11 +11 +6 +12 +6 +9 +7 +7 |
| 0.3 s lead — per 2 s window | +2 +1 +7 +7 +3 +3 +2 +2 +6 +3 | +2 0 +12 +10 0 +12 0 +1 +3 0 | +3 −8 +12 +12 +4 +4 −1 +2 +6 +3 |

So the late start was not only the first word: a take that cannot open its mouth on time stays behind for the whole
clip. With room to open it, most windows sit at 0-3 frames. What is left are the windows around pauses
(2-4 s here, after 「開拍啦！」), where the model keeps talking through the silence. The 3.2 s line with a pause
right after its first word showed the same thing at 0.4 s lead. h3talk now puts 0.3 s before every voice
(`--lead`, 0 to turn off) and still runs avsync on top.

**Five more lines (2026-12-11).** Same photo and canvas, Win哥's cloned voice, seeds 1/2, raw global lag in frames
without and with the 0.3 s lead (the voice's own first audible frame in brackets):

| line | lead 0 | lead 0.3 s |
|---|---|---|
| L1 continuous, no pause, 4.7 s (1) | −2 / +4 | −2 / 0 |
| L2 short phrases and a question, 4.3 s (0) | +8 / +12 | +6 (r 0.13, a weak take) / +1 |
| L3 one word 「帥！」, 0.9 s padded to 2.3 s (0) | +15 / +9 | −1 / 0 |
| L4 soft start 「嗯……」, 6.7 s (3) | +14 / +6 | +2 / +1 |
| L5 fast, excited, 5.2 s (2) | +2 / +2 | +1 / +1 |

The lead helps on every line and matters most where the voice starts hard at frame 0 or with a single word; a
voice that already starts a couple of frames in (L5) was nearly in sync anyway. A soft 「嗯」 three frames in (L4)
was not enough room. avsync after the lead lands every corrected take at 0 ± 0.1. One correction on L3 without the
lead read 9 → 15 after the shift (a one-word clip is too short to measure), so avsync now undoes a shift unless the
result is within 2 frames of 0 or at least halves the lag.

## GX10 (GB10) backend — 2026-12-17

`h3talk --backend comfy` renders on the GX10's ComfyUI (`tools/comfy_flat2v.py`, host `H3_COMFY`, default
`http://100.71.210.79:8188`): FL2VA pruned NVFP4 (MATLOWAI) + pi-H3 1.5 2-step adapter + Sol-Attn (tau 1.0) +
`H3AudioDriveAuto` lock_source (source voice frozen in the AV latent). Setup: `gx10/setup_comfy_h3.sh`.

Win哥「幹！我他媽的也太帥了！」576x768, 90 frames, seeds 1/2/3:

| | M5 h3.c pi2 | GX10 comfy pi2 |
|---|---|---|
| render (warm) | 40.9 s | 26–30 s (cold first run 74 s) |
| mouth lag (avsync) | 1–5 frames before fix | -1 to 0 frames, r 0.46–0.67 (no fix needed) |
| Qwen4 review | — | 9 / 8.6 / 8.6 |

SoL-Refiner still runs on the Mac (~60 s), so end-to-end with `--refine` is ~118 s on both; moving the refiner
to the GX10 is phase 2.

### Phase 2 on the GX10 — SoL-Refiner and FastH3 (2026-12-17)

- **SoL-Refiner on the GX10 works but stays off** (`gx10/solref_server.py`, `gx10/flex_na.py`, opt-in with
  `H3_REFINE=gx10`). NVlabs' Diffusers pipeline, DiT Linear weights FP8 (weight-only, per-row scale) = 20 GiB
  resident, Gemma text features cached per prompt. NATTEN has no aarch64/cu130 wheel and its Flex backend
  recompiles per decoder tile and falls back to dense attention (OOM); diffusers' own flex path builds its
  BlockMask with `create_block_mask`, which is O(N^2) and never finishes on the last stage (97x192x192,
  kernel 11^3). `flex_na.py` builds the BlockMask from window geometry (O(blocks)), matches NATTEN to 0.25%.
  Result for 90 frames -> 1152x1536: **154 s warm, peak 72 GiB** (VAE 2 s, DiT 19 s, decoder ~131 s);
  1024 px decoder tiles OOM. The M5's MLX refiner (custom NA kernel on the neural accelerators) is faster,
  so the default stays: render on the GX10, refine on the M5.
- **FastH3 v2 not tried**: its published GB10 figure is 84 s at 480p, pi-H3 2-step here is 26 s at 576x768.
- Memory plan on the GX10: Basalt `--mmap-experts --vram-reserve-mib 61440` (19.7 GiB, all experts on the GPU,
  no duplicate RAM copy), ComfyUI `--disable-cuda-malloc` so `/free` really returns memory.
