"""Run the lab017 experiment in isolated GPU and CPU interpreters."""

import argparse
import os
import subprocess
import sys

from .paths import PHYSICS


def run(device, module, *args):
    env = os.environ.copy()
    exe = env.get("SORO_" + device, sys.executable)
    if device == "CPU":
        env.pop("PYTHONPATH", None)
        n = env.get("FE_THREADS", "4")
        env.update(MKL_THREADING_LAYER="TBB", MKL_NUM_THREADS=n, OMP_NUM_THREADS=n)
    else:
        env.update(MKL_THREADING_LAYER="SEQUENTIAL", OMP_NUM_THREADS="2")
    subprocess.run(
        [exe, "-B", "-u", "-m", "diffusion_core.physics." + module, *args],
        env=env,
        check=True,
    )


def solve(*keys):
    run("CPU", "worker", *keys)
    for key in keys:
        if not (PHYSICS / (key + ".json")).is_file():
            raise RuntimeError("Missing FE result for " + key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "train", "evaluate"])
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=5)
    args = parser.parse_args()
    if args.first < 1 or args.last < args.first:
        parser.error("Expected 1 <= first <= last")
    subprocess.run([sys.executable, "scripts/check_inputs.py", "physics"], check=True)
    if args.action == "init":
        if PHYSICS.exists() and any(PHYSICS.iterdir()):
            parser.error("Choose an empty physics directory using SORO_RUN")
        run("GPU", "train", "init")
        solve("A")
    elif args.action == "train":
        for j in range(args.first, args.last + 1):
            keys = [f"C{j}", f"B{j}"]
            if any(list(PHYSICS.glob(key + ".*")) for key in keys):
                parser.error(
                    f"Step {j} already has artifacts. Choose a new run or resume after a complete step."
                )
            run("GPU", "train", str(j))
            solve(*keys)
    else:
        if any(PHYSICS.glob("v326A.*")):
            parser.error(
                "Evaluation already started. Archive previous evaluation files first."
            )
        run("GPU", "eval")
        for seed in (326, 331):
            solve(*(f"v{seed}{group}" for group in "ABC"))
        seeds = ["d306", "d307", "d308"]
        run(
            "CPU",
            "remesh",
            "cal",
            *(s + b for s in seeds for b in "ABC"),
            *(f"multi{i}" for i in range(5)),
        )
        run("CPU", "paired", "1.5", "cal", *seeds)
        for path in PHYSICS.glob("*.fail"):
            print("Review failure:", path)


if __name__ == "__main__":
    main()
