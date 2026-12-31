"""Fixed-topology sparse solver with phase timing. Only the pattern is reusable."""

from time import perf_counter

import numpy as np
from pypardiso import PyPardisoSolver


class Phases:
    def __init__(self):
        self.s = None
        self.pattern = None
        self.time = {}

    def mark(self, key, t):
        self.time[key] = self.time.get(key, 0.0) + perf_counter() - t

    def close(self):
        if self.s is not None:
            self.s.free_memory(everything=True)
        self.s = self.pattern = None

    def solve(self, A, b):
        b = np.ascontiguousarray(b, dtype=np.float64)
        if self.pattern is None or not (
            np.array_equal(self.pattern[0], A.indptr)
            and np.array_equal(self.pattern[1], A.indices)
        ):
            self.close()
            self.s = PyPardisoSolver(mtype=-2)
            self.s._check_A(A)
            self.pattern = A.indptr.copy(), A.indices.copy()
            self.phase(11, A, b, "symbolic")
        self.phase(22, A, b, "numeric")
        return self.phase(33, A, b, "backsolve")

    def phase(self, k, A, b, name):
        t = perf_counter()
        self.s.set_phase(k)
        out = self.s._call_pardiso(A, b)
        self.mark(name, t)
        return out
