"""PyManopt 2.2.1 endpoints for the test of the PyManopt ports in SchurMOReplication.

Usage (repository root; single-threaded):
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-project --python 3.11 --with pymanopt==2.2.1 --with autograd==1.9.1 \
      --with numpy==2.4.6 --with scipy==1.17.1 \
      python -I test/fixtures/pymanopt_cg_fixture.py test/fixtures/pymanopt_cg_n10.toml

Writes the TOML fixture read by test/test_pymanopt_port.jl: the input A, three starts and, per start, PyManopt's endpoint loss, iteration
count, stop, gradient norm and last step size, and the loss of a second run from the same
start capped at max_iterations = CAP (CAP - 1 line searches), a point on the trajectory before
roundoff dominates (the test compares it with Julia's max_iterations = CAP - 1). Floats are
written with Python's repr (shortest round trip), so Julia reads the same doubles.

Problem: n = 10, the cross-rectangle split mask of cut k = 4 (ones where exactly one of i, j
is <= k, src/blockify.jl __split_mask), lambda = 0, i.e. the masked loss
||M (.) Q'AQ||_F^2 over SO(10). np.random.seed(20261226), then A = np.random.normal(size=(10, 10))
and three SpecialOrthogonalGroup(10).random_point() draws (PyManopt's own Haar sampler).

Solver: pymanopt.optimizers.ConjugateGradient(max_iterations=50000, min_gradient_norm=1e-8,
verbosity=0), the paper's two stated settings (gradient 1e-8; 50000 iterations, as in the
published-protocol configurations); every other setting is a library default (Hestenes-Stiefel,
AdaptiveLineSearcher, min_step_size 1e-10, max_time 1000 s).
PyManopt counts the start as iteration 1, so `iterations` is one more than the number of line
searches. The endpoint loss is recomputed from the returned point with plain numpy.
"""
import importlib.metadata
import platform
import sys
import warnings

import autograd.numpy as anp
import numpy as np
import pymanopt

# numpy 2.4 on macOS Accelerate raises spurious floating-point flags inside np.linalg.det
# (called by random_point to fix the determinant sign); each start is checked below instead.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy.linalg")

SEED = 20261226
N, K, STARTS = 10, 4, 3
CAP = 30
STOPS = (("max time", "time_cap"), ("max iterations", "iteration_cap"), ("min grad norm", "gradient_tol"),
         ("min step_size", "min_stepsize"), ("max cost evals", "cost_evaluation_cap"))


def matrix(M):
    return "[\n" + "".join("  [" + ", ".join(repr(float(x)) for x in row) + "],\n" for row in M) + "]"


def main(out):
    np.random.seed(SEED)
    A = np.random.normal(size=(N, N))
    manifold = pymanopt.manifolds.SpecialOrthogonalGroup(N)
    starts = [manifold.random_point() for _ in range(STARTS)]
    for s in starts:
        if not (np.linalg.norm(s.T @ s - np.eye(N)) <= 1e-10 and np.linalg.slogdet(s)[0] > 0):
            raise RuntimeError("a start is not in SO(n)")
    idx = np.arange(N)
    mask = ((idx[:, None] < K) != (idx[None, :] < K)).astype(float)

    @pymanopt.function.autograd(manifold)
    def cost(Q):
        return anp.sum((mask * (Q.T @ A @ Q)) ** 2)

    problem = pymanopt.Problem(manifold, cost)
    versions = {p: importlib.metadata.version(p) for p in ("pymanopt", "autograd", "numpy", "scipy")}
    lines = [
        "# PyManopt 2.2.1 endpoints for test/test_pymanopt_port.jl.",
        "# Written by test/fixtures/pymanopt_cg_fixture.py; see its header for the command.",
        f'python = "{platform.python_version()}"',
        *[f'{p} = "{v}"' for p, v in versions.items()],
        f'platform = "{platform.platform()}"',
        f"n = {N}", f"k = {K}", f"seed = {SEED}", "lambda = 0.0", f"capped_max_iterations = {CAP}",
        'optimizer = "pymanopt.optimizers.ConjugateGradient(max_iterations=50000, min_gradient_norm=1e-8, verbosity=0)"',
        "A = " + matrix(A),
    ]
    def run(start, cap):
        res = pymanopt.optimizers.ConjugateGradient(max_iterations=cap, min_gradient_norm=1e-8,
                                                    verbosity=0).run(problem, initial_point=start)
        Q = res.point
        stop = next((code for text, code in STOPS if text in res.stopping_criterion), res.stopping_criterion)
        return res, float(np.sum((mask * (Q.T @ A @ Q)) ** 2)), stop

    for start in starts:
        res, loss, stop = run(start, 50000)
        capped, capped_loss, capped_stop = run(start, CAP)
        lines += ["", "[[restart]]", "start = " + matrix(start), f"final_loss = {loss!r}",
                  f"iterations = {res.iterations}", f'stop = "{stop}"',
                  f"gradient_norm = {float(res.gradient_norm)!r}", f"step_size = {float(res.step_size)!r}",
                  f"capped_loss = {capped_loss!r}", f"capped_iterations = {capped.iterations}",
                  f'capped_stop = "{capped_stop}"']
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
