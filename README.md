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

Use Linux, NCCL, six BF16-capable H100s, the published pretraining corpus and Python 3.10+. Install a CUDA PyTorch distribution compatible with the host, then `python -m pip install -e '.[test]'`. The corpus directory contains the train, validation and test releases; their manifest hashes and the complete training command line are in [seed17.json](launch/seed17.json).

```bash
export CORPUS=/path/to/pretraining
export CL_RUN=/path/to/experiments/dual-stream-cl-srsa-w256-v1
commit=$(git rev-parse HEAD)
bash launch/run.sh qa "$commit"
bash launch/run.sh profile "$commit"
bash launch/run.sh train "$commit"
# Resume a run with a saved latest.pt
# bash launch/run.sh resume "$commit"
```

The profile and formal runs start with separate models and optimizer states. The profile uses a 2,048 × 128 stress update on every rank, a two-window clean evaluation at the same geometry, eight warm-up updates, and 36 frozen full updates drawn from the real corpus. The frozen groups index the 30,000-update seed-17 consumption order. Each update includes four single-window microbatches per rank, both views, three globally normalized losses, backpropagation, gradient clipping, NCCL synchronization and AdamW. Per-rank timing, shapes, memory and scores go into `acceptance/<git-sha>/updates.jsonl`; the weighted mean, p50, p90, maximum allocated/reserved bytes and a training-only time estimate go into `acceptance.json`. cuFFT/driver allocations outside the PyTorch allocator are not separately itemized. The launcher gates formal training on the matching SHA, test record, successful profile, identical resolved plan and corpus hashes.

The official run trains from scratch for 30,000 updates at global batch 24, with 3,000 warm-up updates followed by cosine decay. It saves recovery checkpoints every 1,000 updates and selects on the full selection split at 8k, 16k, 24k and 30k, then calibrates and tests the selected checkpoint. Run artifacts live under `$CL_RUN/checkpoints/seed-17/`. Training and evaluation load the explicit CL architecture ID and configuration. See [benchmark protocols](BENCHMARKS.md) for downstream inference.
