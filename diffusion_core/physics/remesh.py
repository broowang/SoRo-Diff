import json
import sys
import time
import traceback

import numpy as np

from experiments.baseline import mesh, sample

from .paths import PHYSICS as P
from .solver import run
from .sparse import Phases


def main():
    for name in sys.argv[1:]:
        ph = Phases()
        try:
            start = time.time()
            a = np.load(P / (name + ".npz"))
            target = sample(str(a["sid"]))[1]
            d = mesh(a, 2.0)
            print(name, flush=True)
            r = run(d, {}, ph)
            r.update(
                target=target.tolist(),
                norm=float(np.linalg.norm(r["U"] - target)),
                total=time.time() - start,
            )
            print(name, r["norm"])
            (P / (name + ".json")).write_text(json.dumps(r, indent=2))
        except Exception:
            traceback.print_exc()
            (P / (name + ".fail")).write_text(traceback.format_exc())
        finally:
            ph.close()


if __name__ == "__main__":
    main()
