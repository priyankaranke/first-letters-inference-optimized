# First Letters optimized inference

Run Studio, Expanded9 and Youssef with the accepted independent-tile GPU pipeline.
The repository contains the model definitions, native preprocessing/plane selection,
Triton kernels, cuDNN fusion, checkpoint pins, lease protocol, profiling tool and CLI.
It does not need the original task catalog, source snapshot, dashboard or another code checkout.

**Start here as an agent:** use the command below. Read AGENTS.md. Do not run the
upstream model repository's inference helper: it has different defaults and slower
execution. Compilation, GPU, checkpoint or memory failures must be resolved explicitly;
there is no automatic eager, CPU, smaller-batch or legacy fallback.

## Install on the GPU host

Validated platform: Linux aarch64, NVIDIA GH200, Python 3.14.7, PyTorch
2.11.0+cu128, CUDA 12.8, cuDNN 9.19.0.56 and Triton 3.6.0. Dependencies are pinned.
The engine checks the GPU, PyTorch/CUDA/cuDNN and Triton versions before allocating models.
Other GPUs need an explicitly authorized measured profile; this package does not claim
a validated speedup on them.

```bash
git clone https://github.com/priyankaranke/first-letters-inference-optimized.git
cd first-letters-inference-optimized
./bootstrap.sh /path/to/python3.14
.venv/bin/hf auth login
.venv/bin/python -m first_letters_inference prepare --model all
```

Bootstrap installs the pinned environment; prepare downloads about 2.1 GB of weights
to the normal Hugging Face cache. Studio and Expanded9 require existing access to
Priyank's private HF models. No credential belongs in this repository. If checkpoints
already exist on the host, skip prepare and supply `--checkpoint`; every supplied
file is checked against its SHA256. No CT or weights are stored in Git.

On the original host, the already installed
`/home/ubuntu/PHerc0846A-spiral/env/fit/bin/python` plus Python dependencies in
`/home/ubuntu/PHerc0175A-fullheight-20260927/runtime/ensemble-ink` provide the validated
environment; add that dependency directory and this checkout to PYTHONPATH to reuse
it without another environment download. These paths are conveniences, not package
dependencies.

## Run inference

```bash
.venv/bin/python -m first_letters_inference infer \
  --model studio --input /remote/surface/ct17.npy --layout rendered17 \
  --normal-sign 1 --mask /remote/surface/mask.png \
  --output /remote/results/studio.npy

.venv/bin/python -m first_letters_inference infer \
  --model expanded9 --input /remote/surface/ct17.npy --layout rendered17 \
  --normal-sign 1 --mask /remote/surface/mask.png \
  --output /remote/results/expanded9.npy

.venv/bin/python -m first_letters_inference infer \
  --model youssef --input /remote/surface/ct24.npy --layout native24 \
  --normal-sign 1 --output /remote/results/youssef.npy \
  --coverage-output /remote/results/youssef-coverage.npy
```

Use the **verified physical normal sign** for your surface; 1 above is an example,
not an orientation guess. `--normal-sign` is mandatory. Choose new output paths.
The CLI prints runtime, tile count, timings and input order to stdout and writes
float32 [H,W] probabilities. Youssef coverage can be saved separately because only
fully supported tiles are predicted.

The CLI takes the shared GPU lease automatically using
`~/.cache/vesuvius-gpu/exclusive.lock` and `donor-priority.json`.
An active lock or reserved gate stops execution. It never kills another workload,
clears an owner's gate, queues a ROI sweep or grants itself resource authorization.
`VESUVIUS_GPU_LEASE_DIR` may select the agreed lease directory on another host.
When run inside the existing lease wrapper, its ownership token is reused.

For a long-lived worker, reuse one Engine across surfaces to amortize compilation:

```python
import numpy as np
from first_letters_inference.lease import acquire
from first_letters_inference.input import orient_stack
from first_letters_inference.engine import Engine

with acquire():
    engine = Engine("studio", "/remote/checkpoints/studio.safetensors")
    raw = np.load("/remote/surface/ct17.npy", mmap_mode="r")
    volume = orient_stack(raw, "studio", "rendered17", normal_sign=-1)
    mask = np.load("/remote/surface/support.npy") > 0
    probability, coverage, statistics = engine.predict(volume, mask)
    np.save("/remote/results/studio.npy", probability)
```

## Exact input and prediction contract

Input is **surface-rendered uint8 [D,H,W]** at its native physical mapping and pitch,
approximately 8–9 micrometers for these models. It is not a raw 3D scan or normalized
float image. There is no XY resampling, percentile normalization, TTA or thresholding.
Preserve the renderer's UV/physical coordinate mapping, plane offsets, center plane
and verified depth order. This package performs inference only; it does not alter
flattening iterations or the upstream rendering contract.

| Model | Plane selection and order | Independent tile recipe |
|---|---|---|
| Studio / Expanded9 | `model16`: exactly 16 planes, reverse those if sign=-1. `rendered17`: reverse the full 17-plane stack if needed, then take [:16]. | Clamp200 × float32(1/255); BF16; 128px input with per-crop reflection, center96 output; stride64; pixel-centered Hann96; probability numerator / weight sum; batch32. |
| Youssef | `native24`: exactly 24 planes, reverse if needed. `rendered32`: select [3:27] first, then reverse the selected 24. | Clamp200 × float32(1/255); learned per-tile InstanceNorm; original internal trilinear 96×256×256; FP16; 64px tiles; stride21; batch16. |

Studio/Expanded9 require an explicit 2D surface support mask. Youssef derives its
coverage by depth maximum >0 and 7×7 elliptical closing, keeps only fully supported
64×64 tiles, and divides its Gaussian-weighted probability sum by **overlap count**,
not weight sum. Sigmoid precedes float32 conversion in Youssef's pinned recipe.
Support and output canvas must match; preserve the full native canvas at boundaries.

Every overlapping crop has independent normalization, boundary context and model
prediction. Features and predictions are never shared between overlapping tiles.
The last partial batch repeats its last valid input only to keep the fixed batch
shape; duplicate outputs are discarded before blending.

## Accepted implementation

- Resident raw uint8 input and coordinates; fused tile gather, clipping, scaling
  and native crop reflection; no per-tile GPU→CPU transfer.
- Studio/Expanded9: project channels before decoder interpolation; aligned 48/96
  channel convolutions; native channels-last convolution; coalesced GroupNorm
  reductions and broadcast normalization/SiLU/padding; fused trilinear upsampling
  and skip concatenation.
- Youssef: evaluation BatchNorm folding, preserved native compiled layout,
  fused channels-last stem ReLU/max-pool, and cuDNN convolution/bias/residual/ReLU
  epilogues on the encoder.
- Fused sigmoid and atomic probability stitching; FP32 accumulation; one final
  map/coverage transfer. Fixed full-graph compilation fails on graph breaks.
- No runtime candidate search. The checked-in accepted choices are always used.

## Measured performance and numerical limits

| Model | Baseline seconds | Optimized seconds | Speedup | Final-map MAE vs baseline |
|---|---:|---:|---:|---:|
| Studio | 16.7463 | 15.0899 | 1.1098× | 5.1640539e-08 |
| Expanded9 | 16.7252 | 15.1206 | 1.1061× | 7.2980917e-08 |
| Youssef | 158.7094 | 139.5561 | 1.1372× | 2.9984156e-05 |

Measured on the same 4096×4096 native region (01-control-w075): 3,515 Hann tiles or 30,398 Youssef tiles. Reference is the latest integrated baseline at the start of this continuation, not an old eager implementation.

The final real-tile checks against the pinned published model on four retained cases gave maximum per-case MAE 0.000126712 (Studio), 0.000073081 (Expanded9), and 0.000390066 (Youssef). GroupNorm broadcasting matched its already checked predecessor exactly on those tiles.

| Final package, full native input | Input bytes | Open/mask seconds | Coordinate seconds | Input H2D seconds | Real batch forward ms |
|---|---:|---:|---:|---:|---:|
| studio | 1,122,854,400 | 0.2117 | 0.0405 | 0.0155 | 134.802 |
| expanded9 | 1,122,854,400 | 0.2099 | 0.0384 | 0.0153 | 136.007 |
| youssef | 1,684,281,600 | 0.6163 | 0.0433 | 0.0099 | 71.457 |

The full-stack profile used a forward-order contiguous view: host materialization was effectively zero-copy. Reversed or spatially sliced views can require a contiguous copy and must be measured separately. Hann GroupNorm application dropped from about 20 ms to 14.3–14.5 ms per batch by broadcasting shared statistics/affine parameters. The fused cuDNN kernels visibly include bias/ReLU epilogues; large standalone residual activation passes are eliminated. The final profiles have no host/device copies inside the model forward. Remaining hot spots are 3D convolutions, particularly Youssef’s single-channel stem.

These are same-stride warm inference-pipeline comparisons on retained real native
CT regions on one GH200. Timings include coordinate selection, host contiguity/H2D,
model evaluation, blending, finalization and D2H. Disk opening/materialization and
first-time compilation are recorded separately. They exclude flattening, rendering,
uploading and any stride change. The OS cache was warm/mixed; there is no cold-storage
throughput claim. A microkernel speedup is not reported as a pipeline speedup.

The acceptance requirement is finite probabilities and MAE <=0.04 on each checked
case. This is an approximation limit against the pinned implementation, not a model
accuracy or generalization claim. Large maximum pixel errors are not hidden by MAE;
retained measurements include maximum and positive-pixel error.

## Profile the real critical path

```bash
.venv/bin/python -m first_letters_inference.profile \
  --model studio --input /remote/surface/ct17.npy --layout rendered17 \
  --normal-sign 1 --mask /remote/surface/mask.png \
  --checkpoint /remote/checkpoints/studio.safetensors
```

The tool selects spatially distributed real tiles, reports input/mask preparation,
contiguous materialization and input transfer separately, warms compilation once,
then profiles a real forward with shapes, allocation sizes, copies and GPU kernels.
It writes JSON to stdout; `--trace /remote/profile.json` explicitly opts into a
Chrome trace file. It does not restart or run a ROI sweep.

Profiler observations must be interpreted carefully: CompiledFxGraph range annotations
overlap child kernels and must not be summed as extra GPU work; profiler-end
synchronization is not a model roundtrip. Allocation totals sum calls and differ from
peak live memory. Nsight Compute/Systems was not installed on the measured host;
no L2 hit-rate or DRAM counter measurement is claimed. The profiler, generated-code
inspection and uninstrumented pipeline timing identified and justified the memory
traffic changes above.

## Do not repeat rejected work

Prior recorded rejections: shared-context/macro tiling (violates independent tile
predictions), internal spatial/depth resizing and model pruning (withdrawn), the
tested FP8 convolution and pointwise networks (slower despite some faster individual
kernels), the polyphase Youssef stem (slower), batch-size/CUDA-graph searches (no
material improvement), and prior layout configurations that lost whole-model time.

This continuation also rejected the FP16 pointwise linear rewrite, cuDNN heuristic
toggle on the existing cached path, and zero-padding the single-channel stems to
eight channels. The latter increased work and lost whole-model throughput even
though its probability differences passed. Keep accepted changes together and
measure the complete model/pipeline when exploring a genuinely new hypothesis.

See THIRD_PARTY_NOTICES.md for upstream source attribution. The immutable model
repository revisions and checkpoint checksums live in
`first_letters_inference/weights.py`.
