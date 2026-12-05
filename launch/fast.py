"""Start a bounded probe or a formal six-card CL-SRSA run from a verified commit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .release_profile import HERE, launch_arguments, release_contract
from shifted_attention.data import REPLACEMENT_EDITION
from shifted_attention.view_training import read_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("probe","train","resume"))
    parser.add_argument("--commit", required=True, help="Full Git SHA verified against origin/main")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path, help="CL-specific, per-UUID measured capacity policy")
    parser.add_argument("--allocator-cap-gib",type=float,nargs=6,help="Six per-rank caps for a whole-window run")
    parser.add_argument("--updates", type=int, default=6, help="Measured updates for probe")
    parser.add_argument("--warmup-updates", type=int, default=2, help="Unmeasured updates for probe")
    opts=parser.parse_args()
    repo=HERE.parent
    sha=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    dirty=subprocess.check_output(["git","-C",str(repo),"status","--porcelain","-uno"],text=True)
    if sha!=opts.commit or dirty:
        parser.error("Expected a clean checkout of the exact requested commit")
    corpus=opts.dataset.resolve()
    out=opts.output.resolve()
    contract=release_contract(corpus,hash_files=True)
    if contract["edition"]!=REPLACEMENT_EDITION:
        parser.error("This preset targets the published 2,016,000-window edition")
    args=launch_arguments(contract)+["--execution-profile","cl-fast-v1"]
    if opts.policy:
        if opts.allocator_cap_gib:
            parser.error("The supplied view policy already specifies six allocator caps")
        policy=read_policy(opts.policy)
        args+=["--view-policy",str(opts.policy.resolve()),"--activation-extra-gib",*map(str,policy["activation_extra_gib"])]
    else:
        args+=["--activation-extra-gib","0"]
        if opts.allocator_cap_gib:
            args+=["--allocator-cap-gib",*map(str,opts.allocator_cap_gib)]
    if opts.action=="probe":
        if out.exists() or opts.updates<1 or opts.warmup_updates<0:
            parser.error("Probe requires a fresh directory and a positive update count")
        args+=["--throughput-updates",str(opts.updates),"--throughput-warmup",str(opts.warmup_updates)]
    elif opts.action=="resume":
        if not (out/"latest.pt").is_file() or (out/"source-commit").read_text().strip()!=sha:
            parser.error("Resume requires a matching run and a recovery checkpoint")
        args+=["--resume"]
    else:
        out.mkdir(parents=True,exist_ok=False)
        (out/"source-commit").write_text(sha+"\n")
    env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","PYTHONUNBUFFERED":"1"}
    env.setdefault("CUDA_VISIBLE_DEVICES","0,1,2,3,4,5")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
    command=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=6",
             "-m","shifted_attention.train","--dataset",str(corpus),"--output",str(out),*args]
    print(json.dumps({"commit":sha,"release":contract,"command":command}),flush=True)
    os.execve(sys.executable,command,env)


if __name__=="__main__":
    main()
