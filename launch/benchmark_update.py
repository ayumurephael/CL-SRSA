"""Six-rank CL-SRSA acceptance: both views, a real AdamW update and all-reduce."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from shifted_attention import train
from shifted_attention.data import Corpus, REPLACEMENT_EDITION, atomic_json, build_index, collate, consumption_order
from shifted_attention.model import ShiftedAttentionModel
from launch.release_profile import launch_arguments, profile_groups, release_contract


HERE = Path(__file__).resolve().parent
INPUTS = ("values", "observed", "time", "channel_valid", "row_valid")
GIB = 2 ** 30


def stress_sample(rank, shape):
    gen = torch.Generator().manual_seed(17000 + rank)
    t, n = shape
    return dict(values=torch.randn(t, n, generator=gen), observed=torch.ones(t, n, dtype=torch.bool),
                time=torch.arange(t, dtype=torch.float64), channel_valid=torch.ones(n, dtype=torch.bool),
                Y=torch.arange(t) >= t // 2, Y_known=torch.ones(t, dtype=torch.bool),
                R=torch.arange(n) == rank, R_known=torch.ones(n, dtype=torch.bool),
                E=torch.ones(n, dtype=torch.bool), index=rank)


def update(net, opt, batches, ids, cfg, device, seed, lr):
    masks = [train.masks(b) for b in batches]
    draws = [train.reconstruction_coordinates(b, cfg.patch_width, seed, [0], [wid])
             for b, wid in zip(batches, ids)]
    counts = sum(torch.stack((v[0].sum(), v[1].sum(), draw[1]))
                 for v, draw in zip(masks, draws)).to(device)
    dist.all_reduce(counts)
    if not (counts > 0).all():
        raise ValueError("The acceptance update must exercise all three training objectives")
    weights = train.task_weights(counts, dist.get_world_size())
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    sums = torch.zeros_like(weights)
    for i, (cpu, valid, (selected, _)) in enumerate(zip(batches, masks, draws)):
        batch = {k: v.to(device, non_blocking=True) for k, v in cpu.items() if k not in ("index", "ordinal")}
        with net.no_sync() if i + 1 < len(batches) else nullcontext():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(*(batch[k] for k in INPUTS), reconstruction_mask=selected.to(device))
            loss, partial = train.scaled_loss(out, batch, tuple(x.to(device) for x in valid), weights)
            loss.backward()
        sums += partial
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    dist.all_reduce(sums)
    return torch.cat((sums / counts, norm.view(1), counts))


def collect(row):
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, row)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--dataset", type=Path, required=True)
    args = p.parse_args()
    recipe = json.loads((HERE / "seed17.json").read_text())
    contract = release_contract(args.dataset)
    opts = train.argument_parser().parse_args(launch_arguments(contract))
    cfg = train.training_config(opts)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=2))
    if dist.get_world_size() != 6 or train.training_plan(opts, 6, cfg)["accumulation"] != 4:
        raise ValueError("Benchmark requires 6 ranks and 4 windows per rank")
    gpu = torch.cuda.get_device_name(device)
    if "H100" not in gpu or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Expected BF16 H100, found {gpu}")
    torch.manual_seed(opts.seed)
    model = ShiftedAttentionModel(cfg).to(device)
    if sum(p.numel() for p in model.parameters()) != recipe["expected_train_parameters"]:
        raise RuntimeError("Unexpected model parameter count")
    net = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False)
    opt = torch.optim.AdamW(model.decay_parameter_groups(.05), lr=3e-4, betas=(.9, .95), eps=1e-8)
    if rank == 0:
        build_index(args.dataset / "train")
    dist.barrier(device_ids=[rank])
    table = Corpus(args.dataset / "train")
    if table.meta["manifest_sha256"] != contract["manifests"]["train"]:
        raise ValueError("Training release differs from the frozen benchmark")
    order = consumption_order(table.table, opts.seed, opts.steps * opts.global_batch)
    groups = profile_groups(table.table, order[:opts.steps * opts.global_batch], opts.global_batch, contract, opts.seed, cfg)
    if len(groups) != 36 or len({g["group"] for g in groups}) != 36:
        raise ValueError("Invalid frozen benchmark schedule")
    updates = list(range(8)) + [g["group"] for g in groups]
    visits = []
    for group in updates:
        start = group * opts.global_batch
        block = order[start:start + opts.global_batch]
        balance = dict(config=cfg, microbatch=opts.microbatch) if contract["edition"] == REPLACEMENT_EDITION else {}
        offsets = train.rank_offsets(table.table, block, 6, 4, **balance)[rank]
        visits.extend((start + int(off), int(block[off])) for off in offsets)
    loader = DataLoader(table, sampler=visits, batch_size=1, collate_fn=collate, pin_memory=True,
                        num_workers=opts.workers, multiprocessing_context="spawn" if opts.workers else None)
    iterator = iter(loader)
    samples = stress_sample(rank, contract["train_shape"])
    stress = collate([samples])
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    maxima = {}
    for ix, group in enumerate([None, *updates]):
        phase = "stress" if ix == 0 else ("warmup" if ix <= 8 else "measure")
        dist.barrier(device_ids=[rank])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        free_before, total = torch.cuda.mem_get_info()
        start = perf_counter()
        if phase == "stress":
            batch = [stress] * 4
            ids = [int(rank * 4 + x) for x in range(4)]
        else:
            batch = [next(iterator) for _ in range(4)]
            ids = [int(bytes(table.table[int(b["index"].item())]["id"]), 16) for b in batch]
        data_sec = perf_counter() - start
        rate = train.learning_rate(ix + 1, opts.steps, opts.warmup)
        stats = update(net, opt, batch, ids, cfg, device, opts.seed, rate)
        torch.cuda.synchronize()
        duration = perf_counter() - start
        if not torch.isfinite(stats).all():
            raise ValueError("Nonfinite pilot statistics")
        shapes = [list(b["values"].shape[1:]) for b in batch]
        row = dict(rank=rank, device=gpu, seconds=duration, data_seconds=data_sec, shapes=shapes,
                   fft_lengths=[1 << (2 * ((t+7)//8) - 2).bit_length() for t, _ in shapes],
                   peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                   free_before=free_before, free_after=torch.cuda.mem_get_info()[0], total=total,
                   losses_and_grad_norm=stats[:4].tolist(), counts=stats[4:].tolist())
        rows = collect(row)
        elapsed = max(r["seconds"] for r in rows)
        record = dict(phase=phase, group=group, seconds=elapsed, ranks=rows)
        records.append(record)
        if rank == 0:
            with (args.output / "updates.jsonl").open("a") as stream:
                print(json.dumps(record), file=stream)
            print(json.dumps(dict(phase=phase, index=ix, seconds=elapsed,
                                  reserved_gib=max(r["peak_reserved"] for r in rows)/GIB)), flush=True)
        if phase == "stress":
            maxima = dict(training_allocated=max(r["peak_allocated"] for r in rows),
                          training_reserved=max(r["peak_reserved"] for r in rows))
            # Selection in the formal trainer starts with the last update's
            # gradients still resident. Drop only unused allocator slabs.
            torch.cuda.empty_cache()
            net.eval()
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                evaluation = collate([stress_sample(rank, contract["evaluation_shape"])] * opts.eval_batch)
                pred = model(*(evaluation[k].to(device) for k in INPUTS))
                for key in ("anomaly_logits", "root_logits"):
                    if not torch.isfinite(pred[key]).all():
                        raise ValueError("Nonfinite evaluation logits")
            torch.cuda.synchronize()
            m = collect([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()])
            maxima.update(evaluation_allocated=max(x[0] for x in m), evaluation_reserved=max(x[1] for x in m))
            del pred
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            net.train()
    if rank == 0:
        measured = [r for r in records if r["phase"] == "measure"]
        durations = [r["seconds"] for r in measured]
        mean = float(np.average(durations, weights=[g["weight"] for g in groups]))
        summary = dict(passed=True, commit=args.commit, architecture_id=cfg.architecture_id,
                       plan=train.training_plan(opts, 6, cfg), warmup=8, measured=len(measured),
                       release=contract, profile_groups=groups, stress_shape=contract["train_shape"],
                       evaluation_shape=contract["evaluation_shape"], stress_bytes=maxima, mean_seconds=mean,
                       median_seconds=float(np.median(durations)), p90_seconds=float(np.percentile(durations, 90)),
                       measured_allocated=max(r["peak_allocated"] for x in measured for r in x["ranks"]),
                       measured_reserved=max(r["peak_reserved"] for x in measured for r in x["ranks"]),
                       optimizer_hours_30k=mean * 30000 / 3600, torch=str(torch.__version__),
                       cuda=torch.version.cuda, cufft_workspace="included in process observations where exposed; no separate vendor counter")
        atomic_json(args.output / "acceptance.json", summary)
        print(json.dumps(summary), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
