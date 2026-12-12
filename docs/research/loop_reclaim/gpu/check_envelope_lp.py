"""Optional independent SciPy check of all 12 offline policy bounds on n33."""

from pathlib import Path
import json
from statistics import mean
from reload_envelope import point, policies
from scipy.optimize import linprog
import numpy as np

cs = json.loads((Path(__file__).resolve().parents[1] / "evidence/reload03.json").read_text())[
    "cases"
]
for keys in (["stream1", "native2", "stream2"], ["stream1", "native2", "stream2", "thin-4-128"]):
    for budget in (5, mean(point(c, "bytes2")[0] - point(c, "stream1")[0] for c in cs)):
        for mode in ("static", "global", "each"):
            data = np.array([[point(c, k) for k in keys] for c in cs])
            if mode == "static":
                data = data.mean(0, keepdims=True)
            n, k, _ = data.shape
            one = np.kron(np.eye(n), np.ones((1, k)))
            lhs = one * data[:, :, 0].ravel()
            rhs = data[:, 0, 0] + budget
            if mode != "each":
                lhs = lhs.sum(0, keepdims=True)
                rhs = rhs.sum(keepdims=True)
            lp = linprog(data[:, :, 1].ravel() / n, A_ub=lhs, b_ub=rhs, A_eq=one, b_eq=np.ones(n))
            assert lp.success and abs(lp.fun - policies(cs, keys, budget, mode)) < 1e-6
print("independent LP checks passed")
