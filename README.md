# CL-SRSA

CL-SRSA (Convolutional Lag-Aligned Soft-Routed Spatiotemporal Attention) learns from multivariate observations to produce a root logit per channel and an anomaly logit per timestamp. Eight independent blocks each maintain a 256-dimensional within-channel temporal stream and a 256-dimensional relation stream. The final shared representation is 512-dimensional. Pretraining adds point reconstruction on a separately masked view of the same episode.

## Architecture

After temporal attention, each of eight relation heads builds two slots. For each receiver channel and slot, the router scores all other donor channels at all structurally supported signed patch lags. Salience-weighted zero-padded FFT cross-correlations estimate the scores, with learnable overlap shrinkage and two directional lag penalties. The softmax jointly normalizes donor and lag. Convolving donor keys, values and masks with these weights aligns each slot to the receiver clock. The query then attends to the live slot/time tokens with a relative-position bias and a learned coordinate-wise gate. One lag unit equals an eight-row patch. A positive lag means the receiver time is later than the donor time. This is an offline bidirectional model.

[FFT routing and synthesis](shifted_attention/cl_lag.py) · [gated relation update](shifted_attention/cl_channel.py) · [backbone and readouts](shifted_attention/model.py) · [direct indexed reference tests](tests/test_cl_oracle.py)

The input contract is `values[B,T,N]`, `observed[B,T,N]`, physical `time[B,T]` (float64), `channel_valid[B,N]` and optional `row_valid[B,T]`. Preserve the actual time grid, including interior missing rows. Use the corpus normalization during pretraining and the protocol's fixed or historical reference at inference. The architecture has 29,542,083 trainable parameters. Removing the training-only reconstruction head and mask embedding leaves 29,016,002 parameters.

```python
import torch
from shifted_attention import CLSRSA

model = CLSRSA().eval()
x = torch.randn(1, 97, 4)
observed = torch.isfinite(x)
clock = torch.arange(97, dtype=torch.float64)[None]
channels = torch.ones(1, 4, dtype=torch.bool)
with torch.inference_mode():
    out = model(x, observed, clock, channels)
    point = torch.where(out["anomaly_valid"], out["anomaly_logits"].sigmoid(), 0.)
    root = torch.where(out["root_valid"], out["root_logits"].sigmoid(), 0.)
```

## Reproduce the six-GPU run

Use Linux, NCCL, six BF16-capable H100s, the published pretraining corpus and Python 3.10+. Install a CUDA PyTorch distribution compatible with the host, then `python -m pip install -e '.[test]'`. The official replacement corpus has 2,016,000 training windows and uses the original validation, test and calibration data. Its training hash comes from the generator’s verified publication certificate at the root of the release. The seed-17 recipe records the frozen held-out hashes, historical arguments and native-window execution overrides. [Six-GPU recipe](launch/seed17.json)

```bash
export CORPUS=/data1/zhangchen/2026-12-04/release-2016k-data-generator
export SRSA_INDEX_CACHE=/data1/zhangchen/2026-12-04/reader-cache
export CL_RUN=/path/to/experiments/dual-stream-cl-srsa-w256-v1
commit=$(git rev-parse HEAD)
bash launch/run.sh qa "$commit"
bash launch/run.sh profile "$commit"
bash launch/run.sh train "$commit"
# Resume a run with a saved latest.pt
# bash launch/run.sh resume "$commit"
```

Wait for the generator to publish `COMPLETE.json` and use a fresh `CL_RUN` for each edition. The replacement profile runs an 8,192 × 128 dual-view training stress update per rank and a two-window 2,048 × 128 clean evaluation matching the frozen held-out geometry. The profile also runs eight warm-up updates and 36 probability-sampled full updates from the actual 30,000-update schedule, stratified by estimated compute. It records group IDs, stratum weights, memory, timing, resolved training plan and manifest hashes under `acceptance/<git-sha>/`. The launcher checks the commit, release, stress shapes, plan and corpus contents before training. The historical 1.68M edition retains its original stress shape and group list. The new profile and the production run use the same tile sizes, masked second view, decoder rematerialization and rank assignment.

The seed-17 schedule visits 720,000 unique windows: 120,000 healthy and 480,000 faulty from the reference recipe, plus 24,000 healthy and 96,000 faulty from the sustained recipe. Sampling preserves channel width, eligible fault counts and modes, reference template/severity and duration/window-width representation within finite-budget strata. The four shuffled portions of the schedule distribute sparse strata over training. Within each update, six ranks use retained rows, channels, dual-view computation and FFT geometry to balance work. Every rank receives four windows, including full 4,096- and 8,192-row examples. After publication use `python -m shifted_attention.consumption --dataset "$CORPUS" --seed 17 --budget 720000 --output sampling.json` to inspect actual point supervision and root exposure.

The official run trains from scratch for 30,000 updates at global batch 24, with 3,000 warm-up updates followed by cosine decay. It saves recovery checkpoints every 1,000 updates and selects on the full selection split at 8k, 16k, 24k and 30k, then calibrates and tests the selected checkpoint. Run artifacts live under `$CL_RUN/checkpoints/seed-17/`. Training and evaluation load the explicit CL architecture ID and configuration. See [benchmark protocols](BENCHMARKS.md) for downstream inference.

## Fast six-GPU execution for the replacement release

`cl-fast-v1` keeps the two 256-dimensional streams, all eight blocks, all legal channel/lag pairs, the reconstruction mask draw, and the global normalization of each objective. The FFT alignment caches the view-specific support across blocks and combines donor stripes with a running softmax maximum. Large slot/time attention matrices are recomputed by receiver stripe on backward. PyTorch indexing remains available for lag gradients on devices outside the tested Triton configuration.

For a bounded measurement, use a clean checkout of the published SHA and a fresh output directory. Quotas are in GiB of PyTorch allocator memory, in `CUDA_VISIBLE_DEVICES` order. Reserve additional memory for the CUDA context, NCCL, and other jobs. Replace the shell variables below with limits for the six GPUs at launch time.

```bash
python -m launch.fast probe --commit "$VERIFIED_SHA" --dataset "$CORPUS" \
    --output "$CL_RUN/probe-joint" --allocator-cap-gib $SIX_CAPS --warmup-updates 2 --updates 6
python -m launch.fast probe --commit "$VERIFIED_SHA" --dataset "$CORPUS" \
    --output "$CL_RUN/probe-views" --policy "$CL_DEVICE_POLICY" --warmup-updates 2 --updates 6
python -m launch.fast train --commit "$VERIFIED_SHA" --dataset "$CORPUS" \
    --output "$CL_RUN/checkpoints/fast-seed-17" --policy "$CL_DEVICE_POLICY"
```

Use `resume` with the same formal directory and policy for recovery. Each probe uses the ordinary seed-17 finite sampler, actual optimizer and six DDP ranks, writes per-rank elapsed time, distinct executed view shapes and allocated/reserved memory to `throughput.json`, and exits at its configured limit. Probes create independent output directories. Measure long windows separately because the opening updates need not contain an 8,192 × 128 example.

The per-host policy is JSON. Set `architecture_id` to `dual-stream-cl-srsa-w256-v1`, and provide six `allocator_caps_gib`, six `activation_extra_gib`, and six `cards` ordered by logical rank. Optional `evaluation_caps_gib` overrides evaluation limits. Each card has its physical `device_uuid`, `minimum_free_mib`, `evidence` identifying its CL-SRSA measurement, and `limits` keyed by `joint`, `clean`, and `masked`. Each limit is a list of [maximum retained time rows, maximum channels] pairs. Use `fallback_joint_limits` for joint shapes verified with activation extra set to zero. Recheck allocator quotas, held-out evaluation shapes, physical UUIDs and all shape ceilings on the intended host. SRSA memory limits and SRSA throughput estimates do not quantify CL's FFT and slot/time workload.

With a policy, the largest six windows of an update can distribute clean supervision and masked reconstruction to different ranks. Mixed updates execute 30 view tasks for 24 distinct sampler positions. Whole-window fallback executes 24 joint tasks. Both globally normalize the same two supervised losses and the same masked scalar positions; both consume exactly 24 visits. New checkpoints record observed clean/masked physical addresses alongside canonical indices. A complete update with no admissible placement raises an error before its windows are consumed. The original `recipe` remains available for direct comparisons.
