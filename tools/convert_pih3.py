#!/usr/bin/env python3
"""Build an h3.c FL2VA bundle for pi-H3 (Lakonik/pi-H3): the pruned Comfy-Org base with a pi-H3 adapter merged.

pi-H3 is trained on the *pruned* MiniMax-H3 (Comfy-Org/MiniMax-H3 `minimax_h3_fl2va_pruned_*`, the same weights as
multimodalart/MiniMax-H3-Pruned): its time embedder is the 1025 x 8 `adaln_t_table` and every AdaLN projection is
8 wide. h3_dit_schedule.c reads that table when it is present. A pi-H3 adapter (diffusers names) holds

  * rank-64 LoRA (alpha = rank) on attn.to_out.0, ff.net.0.proj and ff.net.2 of every block -- folded in exactly
    here, in float before requantizing. diffusers' fused SwiGLU is [value; gate] where h3.c's mlp.fc1 is
    [gate; value], so fc1's B rows are swapped by halves;
  * full replacements of every block's adaln_proj.linear.weight [96768, 8], norm_out.{linear,norm} and the
    video/audio output heads (the base biases of the block AdaLN are kept unless the adapter has them); the DWD
    adapters also replace the last blocks' out_proj / fc1 / fc2 and AdaLN biases outright. Their dwd_* head
    is left for tools/pih3_dwd.py.

Its sampler is plain flow Euler (pi-Flow DX policy with one grid point), video shift 12 / audio shift 3, entered on
the base clock linspace(1, s / (N - 1 + s), N) with s = final_step_size_scale (0.5 for pi-H3 1.5) -- pass that to
h3 as H3_SIGMA_BASE.

    convert_pih3.py PRUNED_INT8_CONVROT.safetensors ADAPTER.safetensors NATIVE_TRANSFORMER_DIR DST_DIR
"""
import argparse, json, os, re, shutil, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quantize_h3_int8 import ShardWriter, quantize_rows, read_header  # noqa: E402
from convert_comfy_int8 import Source, Native, qkv_layout, to_bf16  # noqa: E402

LORA_TARGETS = {"attn.to_out.0": "attn.out_proj", "ff.net.0.proj": "mlp.fc1", "ff.net.2": "mlp.fc2"}
OVERRIDES = {"norm_out.linear.weight": "final_layer.adaln_proj.linear.weight",
             "norm_out.linear.bias": "final_layer.adaln_proj.linear.bias",
             "norm_out.norm.weight": "final_layer.norm.weight",
             "proj_out.weight": "final_layer.video_out.weight",
             "proj_out.bias": "final_layer.video_out.bias",
             "audio_proj_out.weight": "final_layer.audio_out.weight",
             "audio_proj_out.bias": "final_layer.audio_out.bias"}


def adapter_tensors(path):
    head, base = read_header(path)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    dt = {"F16": np.float16, "F32": np.float32, "BF16": np.uint16}

    def get(k):
        info = head[k]; a, b = info["data_offsets"]
        arr = mm[base + a:base + b].view(dt[info["dtype"]]).reshape(info["shape"])
        if info["dtype"] == "BF16":
            return (arr.astype(np.uint32) << 16).view(np.float32)
        return arr.astype(np.float32)

    loras, overrides = {}, {}
    for k in head:
        if k == "__metadata__" or k.startswith("dwd_"):
            continue  # DWD head: run by tools/pih3_dwd.py, not by h3
        m = re.match(r"transformer_blocks\.(\d+)\.(.+)\.lora_A\.weight$", k)
        if m:
            block, module = m.groups()
            native = f"blocks.{block}.{LORA_TARGETS[module]}.weight"
            A, B = get(k), get(k.replace("lora_A", "lora_B"))
            if module == "ff.net.0.proj":
                value, gate = np.split(B, 2, axis=0)
                B = np.concatenate([gate, value], axis=0)
            loras[native] = (A, B)
            continue
        if ".lora_B." in k:
            continue
        m = re.match(r"transformer_blocks\.(\d+)\.adaln_proj\.linear\.(weight|bias)$", k)
        if m:
            overrides[f"blocks.{m.group(1)}.adaln_proj.linear.{m.group(2)}"] = get(k)
            continue
        m = re.match(r"transformer_blocks\.(\d+)\.(attn\.to_out\.0|ff\.net\.0\.proj|ff\.net\.2)\.weight$", k)
        if m:  # DWD adapters train the last blocks in full
            w = get(k)
            if m.group(2) == "ff.net.0.proj":
                value, gate = np.split(w, 2, axis=0)
                w = np.concatenate([gate, value], axis=0)
            overrides[f"blocks.{m.group(1)}.{LORA_TARGETS[m.group(2)]}.weight"] = w
            continue
        if k in OVERRIDES:
            overrides[OVERRIDES[k]] = get(k)
            continue
        raise SystemExit(f"adapter tensor {k} has no h3.c counterpart")
    return loras, overrides


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("adapter"); ap.add_argument("native"); ap.add_argument("dst")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--shard-gb", type=float, default=5.0)
    a = ap.parse_args()
    src = Source(a.src)
    reference = Native(a.native)
    native = {}
    for fn in sorted(os.listdir(a.native)):
        if fn.endswith(".safetensors"):
            native.update(read_header(os.path.join(a.native, fn))[0])
    loras, overrides = adapter_tensors(a.adapter)
    print(f"adapter: {len(loras)} LoRA modules, {len(overrides)} replaced tensors")
    wanted = sorted(k for k in native if not k.endswith("_scale") and not k.startswith("time_embedder."))
    wanted.append("adaln_t_table")
    missing = [k for k in wanted if not src.has(k)]
    if missing:
        raise SystemExit(f"source lacks {len(missing)} tensors, e.g. {missing[:3]}")
    unknown = (set(loras) | set(overrides)) - set(wanted)
    if unknown:
        raise SystemExit(f"adapter targets unknown weights, e.g. {sorted(unknown)[:3]}")
    os.makedirs(a.dst, exist_ok=True)
    writer = ShardWriter(os.path.abspath(a.dst), int(a.shard_gb * 1e9))
    t0 = time.time(); merged = replaced = 0; layouts = {}
    for i, name in enumerate(wanted):
        if name == "adaln_t_table":
            w = src.float_weight(name)
            writer.add(name, "F32", list(w.shape), np.ascontiguousarray(w, np.float32).tobytes())
            continue
        info = native[name]
        want, shape = info["dtype"], list(info["shape"])
        w = overrides[name] if name in overrides else src.float_weight(name)
        replaced += name in overrides
        if "adaln_proj.linear" in name:
            shape = list(w.shape)  # pruned: [out, 8]
            want = "BF16"
        if list(w.shape) != shape:
            raise SystemExit(f"{name}: {list(w.shape)} vs native {shape}")
        if name.endswith("attn.qkv_proj.weight"):
            w, how = qkv_layout(w, reference, name)
            layouts[how] = layouts.get(how, 0) + 1
        if name in loras:
            A, B = loras[name]
            w = w + a.strength * (B @ A); merged += 1
        if want == "I8":
            q, scale = quantize_rows(np.ascontiguousarray(w, dtype=np.float32))
            writer.add(name, "I8", shape, q.tobytes())
            writer.add(name + "_scale", "F32", [shape[0]], scale.astype(np.float32).tobytes())
        elif want == "BF16":
            writer.add(name, "BF16", shape, to_bf16(w).tobytes())
        elif want == "F32":
            writer.add(name, "F32", shape, np.ascontiguousarray(w, dtype=np.float32).tobytes())
        else:
            raise SystemExit(f"{name}: dtype {want} not handled")
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(wanted)} tensors ({time.time()-t0:.0f}s)", flush=True)
    writer.flush()
    weight_map, total = {}, 0
    for shard in sorted(f for f in os.listdir(a.dst) if f.endswith(".safetensors")):
        head, _ = read_header(os.path.join(a.dst, shard))
        for k, v in head.items():
            weight_map[k] = shard
            total += v["data_offsets"][1] - v["data_offsets"][0]
    with open(os.path.join(a.dst, "model.safetensors.index.json"), "w") as fh:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, fh, indent=1)
    shutil.copy2(os.path.join(a.native, "config.json"), os.path.join(a.dst, "config.json"))
    print(f"qkv row order: {layouts}")
    print(f"wrote {len(wanted)} tensors ({merged} LoRA merges, {replaced} replaced) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
