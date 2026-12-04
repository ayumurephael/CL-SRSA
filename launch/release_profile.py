"""Resolve the published corpus, launch arguments, and release-specific profiling schedule."""
import hashlib
import json
from pathlib import Path

import numpy as np

from shifted_attention.data import REPLACEMENT_EDITION, ROUND1_EDITION, production_edition
from shifted_attention.rank_balance import estimated_batch_work


HERE = Path(__file__).resolve().parent


def release_contract(root, *, hash_files=False):
    root = Path(root)
    edition = production_edition(root)
    recipe = json.loads((HERE / "seed17.json").read_bytes())
    if edition not in (ROUND1_EDITION, REPLACEMENT_EDITION):
        raise ValueError(f"No six-GPU launch recipe for edition {edition!r}")
    manifests = {}
    for split, legacy_hash in recipe["manifests"].items():
        sha = json.loads((root / split / "_SUCCESS").read_bytes())["manifest_sha256"]
        if (split != "train" or edition == ROUND1_EDITION) and sha != legacy_hash:
            raise ValueError(f"Unexpected {split} manifest for {edition}")
        if hash_files:
            digest = hashlib.sha256()
            with (root / split / "manifest.jsonl").open("rb") as fp:
                for block in iter(lambda: fp.read(4 << 20), b""):
                    digest.update(block)
            if sha != digest.hexdigest():
                raise ValueError(f"Manifest content differs from its release marker: {split}")
        manifests[split] = sha
    return dict(edition=edition, manifests=manifests, train_shape=[8192 if edition == REPLACEMENT_EDITION else 2048, 128],
                evaluation_shape=[2048, 128])


def launch_arguments(contract):
    recipe = json.loads((HERE / "seed17.json").read_bytes())
    args = recipe["arguments"]
    if contract["edition"] == REPLACEMENT_EDITION:
        args[args.index("--no-checkpoint-decoder")] = "--checkpoint-decoder"
        for flag, value in recipe["native_window_overrides"].items():
            args[args.index(flag) + 1] = str(value)
    return args


def profile_groups(table, order, batch, contract, seed, config):
    if contract["edition"] == ROUND1_EDITION:
        return json.loads((HERE / "profile-groups.json").read_bytes())
    # Profile the finite training schedule. Divide real updates into 36 equally
    # populated compute strata and draw one update uniformly from each.
    # The proxy is only for stratification; elapsed time is measured on six GPUs.
    visits = order.reshape(-1, batch)[8:]
    shape_ids = table["t"][visits].astype(np.int32) * 256 + table["n"][visits]
    shapes, inverse = np.unique(shape_ids, return_inverse=True)
    costs = np.asarray([estimated_batch_work(config, 1, int(s) // 256, int(s) % 256) for s in shapes])
    cost = costs[inverse].reshape(visits.shape)
    ranked = np.argsort(cost.sum(axis=1) / 6 + cost.max(axis=1), kind="stable") + 8
    if len(ranked) < 36:
        raise ValueError("At least 36 measured updates are required")
    rng = np.random.default_rng(seed)
    return [dict(group=int(rng.choice(bin_ids)), weight=len(bin_ids) / len(ranked))
            for bin_ids in np.array_split(ranked, 36)]
