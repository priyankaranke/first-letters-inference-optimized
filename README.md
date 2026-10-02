# First Letters optimized inference

Run Studio, Expanded9 and Youssef with the accepted independent-tile GPU pipeline.
The repository contains the model definitions, native preprocessing/plane selection,
Triton kernels, native FP8 cuDNN graphs, fused stem/head kernels, checkpoint pins, lease protocol, profiling tool and CLI.
It does not need the original task catalog, source snapshot, dashboard or another code checkout.

**Start here as an agent:** use the command below. Read AGENTS.md. Do not run the
upstream model repository's inference helper: it has different defaults and slower
execution. Compilation, GPU, checkpoint or memory failures must be resolved explicitly;
there is no automatic eager, CPU, smaller-batch or legacy fallback.

## Install on the GPU host

Validated platform: Linux aarch64, NVIDIA GH200, Python 3.14.7, PyTorch
2.11.0+cu128, CUDA 12.8, cuDNN 9.19.0.56, Triton 3.6.0 and NVIDIA cuDNN
Frontend 1.30.0. Dependencies are pinned. The engine checks the GPU and these
runtime versions before allocating models.
Other GPUs need an explicitly authorized measured profile; this package does not claim
a validated speedup on them.

```bash
git clone https://github.com/priyankaranke/first-letters-inference-optimized.git
cd first-letters-inference-optimized
./bootstrap.sh /path/to/python3.14
.venv/bin/hf auth login
.venv/bin/python -m first_letters_inference prepare --model all
```

Bootstrap installs the pinned environment, including the cuDNN Frontend wheel with
`--no-deps`. Only its native graph API is used; its CUTLASS DSL/CUDA 13 dependencies
are not used or installed. Use bootstrap, not a bare editable pip install.

Prepare downloads about 2.1 GB of weights
to the normal Hugging Face cache. Studio and Expanded9 require existing access to
Priyank's private HF models. No credential belongs in this repository. If checkpoints
already exist on the host, skip prepare and supply `--checkpoint`; every supplied
file is checked against its SHA256. No CT or weights are stored in Git.

On the original host, the already installed
`/home/ubuntu/PHerc0846A-spiral/env/fit/bin/python` plus Python dependencies in
`/home/ubuntu/PHerc0175A-fullheight-20260927/runtime/ensemble-ink` provide the validated
environment together with
`/home/ubuntu/PHerc0175A-fullheight-20260927/runtime/cudnn-frontend`. Add both
dependency directories and this checkout to PYTHONPATH to reuse it without another
environment download. These paths are conveniences, not package dependencies.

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

For a long-lived worker, reuse one Engine across surfaces to amortize compilation.
Run forwards serially on the current CUDA stream: cached cuDNN plans and workspaces
are shared within the process; concurrent streams or threads are not supported.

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
| Studio / Expanded9 | `model16`: exactly 16 planes, reverse those if sign=-1. `rendered17`: reverse the full 17-plane stack if needed, then take [:16]. | Clamp200 × float32(1/255); BF16 residuals / FP8 convolutions; 128px input with per-crop reflection, center96 output; stride64; pixel-centered Hann96; probability numerator / weight sum; batch32. |
| Youssef | `native24`: exactly 24 planes, reverse if needed. `rendered32`: select [3:27] first, then reverse the selected 24. | Clamp200 × float32(1/255); learned per-tile InstanceNorm; original internal trilinear 96×256×256 computed by a fused native-resolution stem; FP8 encoder / FP16 decoder; 64px tiles; stride21; batch16. |

Studio/Expanded9 require an explicit 2D surface support mask. Youssef derives its
coverage by depth maximum >0 and 7×7 elliptical closing, keeps only fully supported
64×64 tiles, and divides its Gaussian-weighted probability sum by **overlap count**,
not weight sum. Sigmoid precedes float32 conversion in Youssef's pinned recipe.
Support and output canvas must match; preserve the full native canvas at boundaries.

Every overlapping crop has independent normalization, boundary context and model
prediction. Features and predictions are never shared between overlapping tiles.
The last partial batch repeats its last valid input only to keep the fixed batch
shape; duplicate outputs are discarded before blending.

## Accepted implementation (v1.1.0)

- Resident raw uint8 input and coordinates; fused tile gather, clipping, scaling
  and native crop reflection; no per-tile GPU→CPU transfer.
- Studio/Expanded9: 68 native FP8 E4M3 cuDNN convolution graphs with aligned
  channels and FAST_FLOAT_FOR_FP8 Tensor Core compute. GroupNorm statistics remain
  FP32; normalization/SiLU/BF16 rounding/scaling/FP8 conversion share one pass.
  Convolution outputs and residuals remain BF16. The activation scale is fixed at
  8, with saturating conversion; weights use one scale per tensor.
- Studio/Expanded9: a custom single-input 3³ Tensor Core stem, plus a fused final
  normalization/SiLU/channel projection/bias/depth-reduction kernel. These remove
  poorly utilized small-channel library convolutions and full 3D head intermediates.
  Decoder projection before interpolation and fused trilinear skip concatenation
  remain enabled. GroupNorm still reduces over the complete independent tile.
- Youssef: the stem composes the original 4× trilinear interpolation, 7³
  convolution, folded bias, ReLU and XY max-pooling directly from normalized
  native 24×64×64 tiles. Three boundary-aware Tensor Core launches handle the
  interior, edge strips and corners. Original interpolation clamping and
  convolution/pool padding are retained. The 96×256×256 upsample and 3.22 GB
  pre-pool FP16 activation (batch16) are never materialized.
- Youssef: encoder activations remain FP8 E4M3 at scale 8 between layers.
  Native cuDNN 3³ convolutions fuse descale/bias/residual/ReLU. Custom 1³
  projections perform Tensor Core GEMM and the same epilogues in one launch,
  reading and writing FP8 directly. Depth maximum and conversion to the unchanged
  FP16 decoder are fused. Learned per-tile InstanceNorm is unchanged.
- Fused sigmoid and atomic probability stitching; FP32 accumulation; one final
  map/coverage transfer. Fixed full-graph compilation fails on graph breaks.
- Fixed accepted schedules: native Youssef stem BM64/BK32/4 warps/1 stage;
  FP8 projections BM128/BN128/BK64/4 warps/3 stages. No runtime candidate search.
  These are fused portions of each forward, not a claim that the entire network
  runs in one kernel.

## Measured performance and numerical limits

The v1.1 comparison below starts from the previously published optimized v1.0
commit `518a6ee68e7139c7b5679cbba342c54b5fdfe230`, rebuilt in the same
process from its immutable engine source. The package API itself produced the
optimized maps. Both paths used the identical 4096×4096 native region
(01-control-w075), 3,515 Hann tiles or 30,398 Youssef tiles, fixed batches and the
same strides. Output coverage matched exactly.

| Model | v1.0 seconds | v1.1 seconds | Speedup | Final-map MAE | Maximum pixel error | Positive-pixel MAE |
|---|---:|---:|---:|---:|---:|---:|
| Studio | 15.1027 | 9.4023 | 1.6063× | 0.00077005 | 0.302425 | 0.010370 |
| Expanded9 | 15.0609 | 9.3825 | 1.6052× | 0.00098652 | 0.439620 | 0.010746 |
| Youssef | 139.5155 | 61.8783 | 2.2547× | 0.00965530 | 0.122336 | 0.012619 |

Map MAE and maximum error are computed over supported pixels; positive-pixel
MAE restricts that set to baseline probability >0.2.

Summing the three measured model runtimes gives 169.68 → 80.66 seconds
(2.104×). This is a sum of inference timings, not a measurement of the
complete rendering/production workflow.

Before the full-map comparison, 64 real tiles per model (16 from each retained
case) were compared with the pinned original model implementation:

| Model | v1.0 forward ms / 64 tiles | v1.1 forward ms / 64 tiles | Maximum per-case MAE | Maximum pixel error |
|---|---:|---:|---:|---:|
| Studio | 274.115 | 170.732 | 0.000885890 | 0.026004 |
| Expanded9 | 273.302 | 170.354 | 0.001021798 | 0.053012 |
| Youssef | 293.302 | 128.735 | 0.020226970 | 0.156250 |

Retained cases: 01-control-w075, 05-fine-field-w076, original-fullheight-w076 and
03-normal-emphasis-w077. Youssef's respective per-case MAEs were 0.020227,
0.017137, 0.018574 and 0.013121. The FP8 encoder trades numerical precision for
throughput within the explicitly accepted probability bound. Large per-pixel
differences can occur even with a small map MAE, as shown above. This is not a
claim of equal model accuracy or generalization to untested surfaces.

The requirement is finite probabilities and MAE <=0.04 on **each** checked real
case, not an average across cases. All comparisons passed. The engine refuses to
return non-finite maps and has no lower-precision, smaller-batch or eager fallback.

### What the critical-path profile established

Real native forwards were profiled with shapes, allocations, copy operations and
GPU kernels. The final full-map pipeline sampled model-forward times of
85.13 ms (Studio, batch32), 85.04 ms (Expanded9, batch32) and 32.53 ms
(Youssef, batch16). Resident tile extraction took about 0.019/0.018/0.0066 ms and
fused probability blending 0.0058/0.0051/0.0043 ms per sampled batch, respectively.
Model computation dominates; per-tile host preparation is already eliminated.

Hann's native FP8 3D convolutions remain the largest cost. Normalization/SiLU/
quantization occupies approximately 14 ms and global GroupNorm reductions 9 ms
per batch; the fused final head is about 0.66 ms. Youssef's 36 fused FP8 pointwise
projections occupy about 12.8 ms per batch. Its original upsample and large
pre-pool stem tensor are absent, and encoder layers no longer round-trip through
FP16 activations. Some small FP16 decoder layout conversions remain; the observed
NCHW↔NHWC kernels total about 0.40 ms per batch.

The final forward profiles have no model GPU↔CPU copies. Recorded
`_to_copy` operations are device-side precision/layout conversions, several
already fused with depth maximum or decoder arithmetic. Global-memory
intermediates were removed by fusion; L2/DRAM traffic was not directly counted.

Input remains resident as uint8. Full native input preparation was measured in
v1.0 and that code is unchanged: approximately 1.12 GB Hann / 1.68 GB Youssef,
0.21/0.62 seconds to open and prepare masks, and 0.010–0.016 seconds input H2D on
this unified-memory GH200. A forward-order contiguous view required no host copy;
reversed or sliced views can require materialization. In the final 4096² run,
coordinate generation took 0.010–0.046 seconds and contiguity/H2D 0.0010–0.0016
seconds. Transfers on GH200 must not be extrapolated to PCIe hardware.

These are same-stride warm inference-pipeline comparisons on retained real native
CT regions on one GH200. Timings include coordinate selection, host contiguity/H2D,
model evaluation, blending, finalization and D2H. Disk opening/materialization
before the timed pipeline and first-time compilation are separate. The comparison
reused warm compiler caches. It excludes flattening, rendering, uploading and any
stride change. OS cache was warm/mixed; there is no cold-storage throughput claim.
A microkernel speedup is not reported as a pipeline speedup.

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

Historical rejections remain recorded: shared-context/macro tiling violates
independent predictions; internal resizing and model pruning were withdrawn;
the former FP8 convolution/pointwise rewrites and 27-cuDNN-convolution polyphase
stem lost whole-model time. Batch-size/CUDA-graph searches, the FP16 pointwise
linear rewrite, cached-path cuDNN heuristic toggles, and zero-padding single-input
stems to eight channels did not improve the accepted pipeline.

The v1.1 implementation addresses different execution costs: Youssef's composed
stem uses three fused kernels rather than 27 library convolutions and an output
shuffle; its pointwise encoder keeps FP8 resident rather than converting every
layer to and from FP16. Hann combines aligned native cuDNN FP8 convolutions with
normalization directly into FP8 and uses FAST_FLOAT_FOR_FP8 compute. Do not
substitute the previously rejected implementations for these accepted defaults.

Additional measured rejections in this continuation:

- Direct FP16 convolution/pooling fusion on the already upsampled Youssef input:
  389–642 ms versus a 293 ms baseline per 64 real tiles. Halo gathers and repeated
  work outweighed removing the intermediate.
- Fused F(2,3) Winograd transforms/GEMM/inverse on early Hann convolutions:
  1.04–6.73 seconds versus 274 ms per 64 tiles. Correctness passed, but registers
  and spills dominated; the inspected kernels reached 255 registers and hundreds
  of spills. Compact and bounded-loop schedules were also slower.
- Unaligned FP8 channels with full FLOAT convolution compute: 333–335 ms versus
  274 ms. Alignment plus native FAST_FLOAT_FOR_FP8 is essential.
- Fully unrolled composed-stem loops: 212–234 ms. Bounded loops reduced register
  pressure and reached 193 ms before the FP8 encoder was added; the selected
  interior/strip/corner kernels had 160/132/71 registers and zero reported spills.
- Larger FP8 pointwise tiles: 137–145 ms versus 129 ms for the selected 128×128 tile.

Keep the accepted changes together and compare complete same-stride model and
pipeline time for any genuinely new hypothesis. The numerical approximation is
intentional and must remain inside the documented real-case probability bound.

See THIRD_PARTY_NOTICES.md for upstream source attribution. The immutable model
repository revisions and checkpoint checksums live in
`first_letters_inference/weights.py`.
