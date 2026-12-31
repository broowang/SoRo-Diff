"""Create the fixed noise used to monitor recovery during baseline training."""

import argparse
from pathlib import Path

import numpy as np


def monitor_noise(seed=30605):
    rng = np.random.default_rng(seed)
    return {
        f"t{t}_r{repeat}_{wall}": rng.standard_normal((8, 3, h, w)).astype(np.float32)
        for t in (0, 100, 500, 900, 999)
        for repeat in range(2)
        for wall, h, w in (("inner", 74, 24), ("outer", 80, 48))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=30605)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez(stream, **monitor_noise(args.seed))
    print(args.output)
