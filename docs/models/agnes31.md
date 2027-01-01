# Agnes 3.1 Flash

[Agnes-AI/Agnes-3.1-Flash](https://huggingface.co/Agnes-AI/Agnes-3.1-Flash) (Apache-2.0) runs on the existing `qwen4exp`
engine at the compiled `kA3b` widths with 48 layers. No C++ or CUDA changes are needed; the converter maps the
checkpoint's renamed `agnes_moe` config fields onto the `qwen4exp` pack format. Runtime features, multi-GPU modes and
serving options match [Qwen4-35B-A3B](qwen4-35b-a3b.md). What each model supports: [models](index.md).

## Architecture

48 layers (36 Gated DeltaNet `agnes_delta_attention`, 12 QSA sparse attention `agnes_global_attention` with a 4-head /
1-KV-head indexer of width 128, compression ratio 4 and token budget 2,048), hidden size 2,048, 16 attention heads
(2 KV heads of 256), partial rotary 0.25 with interleaved M-RoPE `[11, 11, 10]` (`rope_theta` 10,000,000), 4
hyper-connection streams of rank 256, a per-layer n-gram embedding (PLE) on layer 1 (`ple_layer_ids: [2]`, 16 heads of
width 128, 160,003,584 rows), and 256 routed experts per layer (top-8 active, width 512) plus one 512-wide shared
expert. Native context is 1,048,576 tokens.

The checkpoint also includes a 1-layer global-attention MTP drafter (256 BF16 experts), a Qwen3-VL vision tower
(`depth` 27, hidden 1,152 projected to 2,048, patch size 16, temporal patch 2, spatial merge 2, no deepstack layers),
and a 248,320-token tiktoken BPE vocabulary sharing the Qwen4 pre-tokenizer split.

## Pack

Build the `.basalt` file directly from the upstream BF16 checkpoint (`Agnes-AI/Agnes-3.1-Flash`, 37 safetensors shards,
119 GiB). Third-party `compressed-tensors` NVFP4 checkpoints (`weight_packed` / reciprocal `weight_global_scale`) are
not read by the `qwen4exp` converter and also pre-quantize dense attention/GDN projections to 4-bit; converting from
BF16 quantizes every tensor once into the forms the engine reads.

### NVFP4 pack

Three steps build a `--one-copy` NVFP4 pack with `dense_i8`, `head_i8`, `hc_fp8`, an `IQ4_NL` n-gram table, the native
MTP drafter with draft vocabulary, and the vision tower:

```sh
hf download Agnes-AI/Agnes-3.1-Flash

CK=~/.cache/huggingface/hub/models--Agnes-AI--Agnes-3.1-Flash/snapshots/1dee682a8f3fd044fe6fc58c4306cb39124db1e5
MODELS=/home/fran/models/basalt

# 1. NVFP4 experts, IQ4_NL PLE, int8 dense projections (only copy), int8 head, MTP and vision
python3 tools/convert/convert.py --checkpoint "$CK" \
    --expert-device cuda --ple-q iq4_nl --dense-i8 only --head-i8 \
    --name "Agnes-3.1-Flash NVFP4" --out "$MODELS/BASE.basalt"

# 2. FP8 hyper-connection matrices
python3 tools/convert/convert.py --checkpoint "$CK" \
    --splice "$MODELS/BASE.basalt" --hc-fp8 --out "$MODELS/HEAD.basalt"

# 3. Remove duplicate copies replaced by dense_i8, head_i8 and hc_fp8
python3 tools/convert/convert.py --one-copy \
    --splice "$MODELS/HEAD.basalt" --out "$MODELS/Agnes-3.1-Flash-NVFP4.basalt"
```

Add `--workers N` (default 16) to match CPU cores; `--expert-device cuda` uses PyTorch with CUDA for routed-expert
rounding (omit it to run on CPU workers; the rest of step 1 and steps 2–3 always run on CPU workers). Without
`--expert-stats`, default `--expert-batch 32` uses under 1 GiB of VRAM and gives a modest speedup over multi-core CPU;
with `--expert-stats`, the GPU avoids much slower CPU GPTQ Cholesky solves (lower `--expert-batch` if VRAM is tight).

- **Uncalibrated vs calibrated experts:** Without `--expert-stats`, step 1 rounds each 16-value block using a
  least-squares UE4M3 scale search (not naive `amax / 6` scaling). Measured on the same `qwen4exp` `kA3b` geometry,
  least-squares scales capture most of the gain over naive scaling, leaving a small gap to full GPTQ calibration
  ([precision](../precision/qwen4-35b-a3b.md#expert-rounding)). If calibration statistics (`stats.npz`) are collected,
  pass `--expert-stats stats.npz` to step 1.
- **Section sizes (48 layers):** `20.25 GiB` NVFP4 routed experts, `2.0 GiB` `dense_i8`, `0.47 GiB` `head_i8`,
  `0.39 GiB` `hc_fp8`, `10.73 GiB` `IQ4_NL` PLE, plus the dense pool, token embedding, MTP layer and vision tower
  (~35.2 GiB total after `--one-copy`).

### 8-bit MXFP8 pack

For cards with more VRAM (or when maximum fidelity without calibration is preferred), one command builds an 8-bit pack
with MXFP8 routed experts across all 48 layers (~39.8 GiB of experts), Q8_0 dense projections, Q8_0 PLE and `head_i8`:

```sh
python3 tools/convert/convert.py --checkpoint Agnes-3.1-Flash \
    --experts-mxfp8 0-47 --dense-q8-0 --ple-q q8_0 --head-i8 \
    --name "Agnes-3.1-Flash MXFP8" --out Agnes-3.1-Flash-MXFP8.basalt
```

## Expert profile

`basalt serve` requires an expert profile for the pack's geometry (`qwen4exp-48x256`) to fill the VRAM expert tier at
startup; without one, serving refuses to start. Place a `48x256` profile at `data/profiles/qwen4exp-48x256.prof` or pass
`--expert-profile FILE`. When experts spill to host RAM, `--expert-profile-save FILE` records updated expert rankings
learned by the adaptive tier across runs.

## Chat

The converter detects `encoding_agnes_moe.py` and writes `tokenizer.chat_protocol = qwen4`, so `basalt serve` renders
conversations with Basalt's Qwen4 chat encoder (`serve/models/qwen4_encoding.py`) and token-id reply parser (control
tokens `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, tool schemas, tool-role results, segment-level
anti-injection tokenization, and optional `--terse`).

Two differences from the checkpoint's bundled `encoding_agnes_moe.py`:

- **No forced identity system turn:** Basalt does not automatically prepend Agnes's fixed `IDENTITY_SYSTEM` block; pass
  your own system message if you want one.
- **Default reasoning effort:** Defaults to `high` rather than `xhigh`. Request-level `reasoning_effort` (`none`,
  `low`, `medium`, `high`, `max`) and `enable_thinking: false` work as on [Qwen4-35B-A3B](qwen4-35b-a3b.md#chat).

Generation stops on `<|im_end|>` and `<|endoftext|>`, with sampling defaults from `generation_config.json`
(temperature 1.0, top-p 0.95, top-k 20).

## Drafting

On by default (`--spec 8`; `--spec 0` turns it off) using the checkpoint's embedded MTP layer and the shipped
`qwen4-mtp.txt` draft vocabulary. Greedy output is bitwise identical with drafting on or off.

### Experimental DFlash 2 drafter (remapped from Qwen4-35B-A3B)

No official DFlash 2 or DMTP drafter exists for Agnes 3.1 Flash, but the checkpoint shares `Qwen/Qwen4-35B-A3B`'s
weights (`L0–15` and `L28–47` correspond to Qwen4-35B-A3B `L0–15` and `L20–39`, with `L16–19` repeated three times as
`L16–27`, and `embed_tokens[248077]` bit-exact). Because of that `+8` shift,
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) can be attached zero-shot by
remapping its `target_layer_ids` from `[19, 23, 27, 31, 35]` to `[27, 31, 35, 39, 43]` (standard block-input taps; do
not pass `--drafter-hc-mean`):

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /tmp/agnes-dflash2

python3 -c '
import json
p = "/tmp/agnes-dflash2/config.json"
c = json.load(open(p))
c["dflash_config"]["target_layer_ids"] = [27, 31, 35, 39, 43]
json.dump(c, open(p, "w"), indent=2)
'

python3 tools/convert/convert.py \
    --drafter /tmp/agnes-dflash2 \
    --into "$MODELS/Agnes-3.1-Flash-NVFP4.basalt" \
    --undo-dir /tmp/dflash2-undo
```

Verification is exact, so an attached drafter only affects speed, never output. Once attached, `basalt serve` selects
DFlash 2 by default; pass `--drafter mtp` to compare against native MTP, or `--roll-back --into PACK --undo-dir DIR`
to remove the section bit for bit. For higher acceptance than zero-shot remapping, the 5-layer drafter backbone and
`fc` projection can be LoRA-distilled on Agnes 3.1 Flash self-rollouts (tapping block inputs at `[27, 31, 35, 39, 43]`
with the candidate selector codebooks frozen) before attaching.

## Vision and serving

- **Images and video:** Pass `--vision dynamic` (same Qwen3-VL encoder limits, video sampling at 2 fps and
  `--video-max-tokens` budget as [Qwen4-35B-A3B](qwen4-35b-a3b.md#images-and-video)).
- **Memory and cards:** Compared to Qwen4-35B-A3B (40 layers), the extra 8 layers add ~20% to expert and KV cache
  memory (`20.25 GiB` NVFP4 experts across 48 layers; 12 QSA layers instead of 10). On a 32 GB card every NVFP4 expert
  fits in VRAM; on a 16 GB card the remaining experts spill to pinned host RAM with adaptive swaps. Use
  `--ple-io direct` (default) to read the 10.73 GiB `IQ4_NL` n-gram table from NVMe with zero RAM overhead, or
  `--ple-io ram` to lock it in host RAM. Multi-GPU modes (`peer`, `split`, `tensor`, `pool`) work as on
  [Qwen4-35B-A3B](qwen4-35b-a3b.md#memory-and-cards).

```sh
bin/basalt serve Agnes-3.1-Flash-NVFP4.basalt \
    --kv int8 --max-context 131072 --ple-io direct --vision dynamic
```
