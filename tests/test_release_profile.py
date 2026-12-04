import numpy as np
import pytest

from launch.release_profile import launch_arguments, profile_groups
from shifted_attention.data import REPLACEMENT_EDITION, ROUND1_EDITION
from shifted_attention.config import ModelConfig


def test_profile_uses_only_planned_updates_after_warmup():
    # Mimic the finite prefix consumed by the formal launch, with many unused records.
    table = np.zeros(8000, dtype=[("t","u2"),("n","u1")])
    table["t"] = np.resize([256, 4096, 8192], len(table))
    table["n"] = np.resize([1, 4, 32, 128], len(table))
    prefix = np.random.default_rng(5).permutation(len(table))[:24 * 86]
    contract = {"edition":REPLACEMENT_EDITION}
    cfg = ModelConfig()
    groups = profile_groups(table, prefix, 24, contract, 17, cfg)
    assert groups == profile_groups(table, prefix, 24, contract, 17, cfg)
    ids = {g["group"] for g in groups}
    assert len(ids) == 36 and min(ids) >= 8 and max(ids) < 86
    assert sum(g["weight"] for g in groups) == pytest.approx(1.0)
    assert "--checkpoint-decoder" in launch_arguments(contract)
    assert "--no-checkpoint-decoder" in launch_arguments({"edition":ROUND1_EDITION})
