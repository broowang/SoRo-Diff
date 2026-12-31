"""Check local inputs without importing CUDA, TorchFEA or reading checkpoints."""

import argparse
import json
import os
from pathlib import Path

DATA_FILES = (
    "controls_and_conditions.npz",
    "normalizer_and_masks.npz",
    "split.json",
    "source_references.json",
    "surface_supervision.npz",
    "train100_manifest.json",
    "val12_manifest.json",
)
LAB_FILES = (
    "M/M/complete_job.inp",
    "M/M/mesh_arrays.npz",
    "lab017/lab017/complete_job.inp",
    "geometry/geometry/Surface-0_iter-18.npz",
    "geometry/geometry/Surface-1_iter-18.npz",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "generate", "physics", "reference"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--run", type=Path, default=Path(os.getenv("SORO_RUN", "runs/fe_6h"))
    )
    parser.add_argument(
        "--lab", type=Path, default=Path(os.getenv("SORO_LAB", "../lab017data"))
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--monitor-noise", type=Path)
    args = parser.parse_args()
    if args.mode == "generate":
        if not args.checkpoint:
            parser.error("generate needs --checkpoint")
        files = [args.data / "normalizer_and_masks.npz", args.checkpoint]
    else:
        files = [args.data / name for name in DATA_FILES]
        if args.mode == "train":
            files.append(args.monitor_noise or args.run / "config/monitor_noise.npz")
        else:
            files.extend(args.lab / name for name in LAB_FILES)
            if args.mode == "reference":
                files.extend(
                    args.lab / "lab017/lab017" / name
                    for name in ("response.json", "nodal_U.npz")
                )
            else:
                files.extend(
                    args.run / "baseline" / name
                    for name in ("config.json", "training/checkpoint_010000.pt")
                )
    missing = [str(p) for p in files if not p.is_file() or not p.stat().st_size]
    if missing:
        parser.error("Missing or empty inputs:\n  " + "\n  ".join(missing))
    for path in files:
        if path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8-sig"))
    print(
        f"{args.mode}: {len(files)} files present. Model and solver compatibility checked at runtime."
    )


if __name__ == "__main__":
    main()
