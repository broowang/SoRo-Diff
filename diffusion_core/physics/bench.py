import json
import os

import numpy as np

from experiments.baseline import OUT, sample

from .paths import PHYSICS
from .solver import run
from .sparse import Phases


def bench():
    d = dict(np.load(OUT / "mesh_4.0.npz"))
    ph = Phases()
    d["objective"] = sample()[1]
    result = run(d, {}, ph)
    ph.close()
    print(result)
    PHYSICS.mkdir(parents=True, exist_ok=True)
    (PHYSICS / ("bench" + os.getenv("FE_THREADS", "4") + ".json")).write_text(
        json.dumps(result)
    )


if __name__ == "__main__":
    bench()
