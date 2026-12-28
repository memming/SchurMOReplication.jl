# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     notebook_metadata_filter: -jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Finding a hidden chain with SchurMO
#
# *Written primarily by AI agents under human direction: Claude Opus 5.5
# (drafted, revised); GPT-6.1-Sol (reviewed only); GPT-6.3-Astra (reviewed
# only). 2026-12-25.*
#
# **A good fit can recover a hidden chain exactly, but a fit alone does not
# tell you that it did.**
#
# A recurrent weight matrix can look dense in neuron coordinates even when its
# dynamics have a simple organization.
# In this tutorial we hide a chain of interacting modes inside a dense matrix,
# recover it with SchurMO, and check what the recovered representation does
# and does not tell us.
#
# **Where this sits.** Part 1 walks one example slowly through the workflow;
# Part 2 shows when to switch to block discovery or to a search without a
# Schur term.
# The method, its limits and our replication results will be in the replication
# report, which is in preparation; the package README covers usage.
#
# **Setup.** This replication of SchurMO is the Julia package
# `SchurMOReplication`, and this notebook calls it from Python through
# `juliacall`. From the `tutorial/` directory, run once
#
# ```sh
# julia --project=. -e 'using Pkg; Pkg.instantiate()'
# uv sync
# ```
#
# and then open the notebook with `uv run --with jupyterlab jupyter lab`.
# The first Julia call compiles the package and can take a few minutes.
# The numbers quoted in the text come from Julia 1.12.6, the version recorded
# in `Manifest.toml`. `juliacall` may pick another installed Julia, and
# printed values can then differ; to pin it, set the environment variable
# `PYTHON_JULIAPKG_EXE` to the path of the Julia 1.12.6 executable.

# %%
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# juliacall runs Julia in the pinned environment next to this notebook
# (Project.toml and Manifest.toml); offline mode keeps juliapkg from modifying it.
# The repository root also has a Manifest.toml, but only tutorial/ declares PythonCall.
project = Path(os.environ.setdefault("PYTHON_JULIAPKG_PROJECT", str(Path.cwd())))
project_toml, manifest = project / "Project.toml", project / "Manifest.toml"
if not (manifest.exists() and project_toml.exists() and "PythonCall" in project_toml.read_text()):
    raise RuntimeError(f"No tutorial Julia environment in {project}; start the notebook from tutorial/.")
os.environ.setdefault("PYTHON_JULIAPKG_OFFLINE", "yes")
from juliacall import Main as jl  # noqa: E402

jl.seval("using SchurMOReplication, Random; import Manifolds, Manopt")
recorded = re.search(r'julia_version = "([^"]+)"', manifest.read_text()).group(1)
if str(jl.VERSION) != recorded:
    print(f"Running Julia {jl.VERSION}, but Manifest.toml records {recorded}; "
          "printed values can differ from the text (see Setup).")
SEED = 20261109


def show(matrices, titles, signed=True):
    """Heatmaps on one shared color scale: diverging and symmetric when signed."""
    vmax = max(np.abs(m).max() for m in matrices)
    cmap, vmin = ("RdBu_r", -vmax) if signed else ("Greys", 0.0)
    fig, axes = plt.subplots(1, len(matrices), figsize=(3.2 * len(matrices), 3.0), layout="constrained")
    for ax, m, title in zip(np.atleast_1d(axes), matrices, titles):
        image = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=axes, shrink=0.8)
    plt.show()


# %% [markdown]
# # Part 1. One chain, step by step
#
# ## 1. Look at the object first: a chain hidden in a dense matrix
#
# We work in the lower convention of the report: rows are targets, columns are
# sources, and a chain passes activity from mode $j$ to mode $j+1$ through the
# first subdiagonal.
# The diagonal holds distinct negative eigenvalues; read as the continuous-time
# system $\dot x = A x$, the dynamics are stable.
# The chain couples the modes, so in general a mode does not decay
# independently at its diagonal rate; only the first mode, which receives no
# input from the others, does.
# A random orthogonal change of basis $Q_0$ then mixes the modes, and
# $A = Q_0 T_0 Q_0^\top$ is the matrix we would observe.
# Each mode is a column of $Q_0$: a signed pattern of activity across all
# eight neurons.

# %%
rng = np.random.default_rng(SEED)
n = 8
T0 = np.diag(-np.linspace(0.2, 1.6, n)) + np.diag(rng.uniform(0.5, 1.5, n - 1), -1)
Q0, R = np.linalg.qr(rng.standard_normal((n, n)))
Q0 = Q0 * np.sign(np.diag(R))  # Haar-distributed orthogonal basis
A = Q0 @ T0 @ Q0.T
show([A, T0], ["observed A (neuron coordinates)", "hidden chain $T_0$ (mode coordinates)"])

# %% [markdown]
# Every entry of $A$ is nonzero, although the dynamics are a chain.
# The chain pattern we will score against contains the diagonal and the first
# subdiagonal.
# A motif score is the fraction of a matrix's energy, the sum of its squared
# entries, that falls on this pattern; the hidden chain scores exactly one.

# %%
chain_pattern = np.eye(n) + np.eye(n, k=-1)
print("score of the hidden chain:", jl.motif_score(T0, chain_pattern))
print("score of A itself:        ", round(jl.motif_score(A, chain_pattern), 3))

# %% [markdown]
# ## 2. Conventions: what the fit penalizes
#
# Before fitting anything, fix the conventions.
# SchurMO expects a finite real square matrix with targets in rows and sources
# in columns; transpose data stored the other way round.
#
# A mask marks entries to **penalize**, not entries to keep.
# For a chain, `chain_mask(n)` marks only the entries below the first
# subdiagonal.
# The entries above the diagonal are handled by a separate Schur term, so the
# complement of the mask is not the allowed pattern: what the two penalties
# leave free is the diagonal and the first subdiagonal.
# Keep the diagonal in the allowed pattern unless your scientific model
# explicitly excludes it.

# %%
M = np.asarray(jl.chain_mask(n))
above_diagonal = np.triu(np.ones((n, n)), 1)
free = 1 - M - above_diagonal
show([M, above_diagonal, free],
     ["motif mask $M$ (penalized)", "Schur term (penalized)", "left free: the chain"], signed=False)

# %% [markdown]
# ## 3. Before fitting: the spectrum and the naive Schur baseline
#
# Next, inspect the input.
# A real Schur form is exactly lower triangular only when every eigenvalue is
# real; a complex pair needs a two-dimensional block, and the real Schur
# penalty used here cannot then reach zero.

# %%
eigenvalues = np.linalg.eigvals(A)
print("nonreal eigenvalues of A:", int(np.sum(np.abs(eigenvalues.imag) > 1e-10)))
print("real parts of the eigenvalues:", np.round(np.sort(eigenvalues.real), 3))

# %% [markdown]
# The spectrum is real, as constructed.
# A real Schur decomposition already gives an orthonormal basis in which $A$ is
# lower triangular, with the eigenvalues on the diagonal.
# This is the cheap baseline any fit should beat.
# Its block order is whatever the linear-algebra library returns, so the
# couplings need not line up along one subdiagonal.

# %%
naive = jl.lower_schur(A)
T_naive = np.asarray(naive.T)
print("naive Schur chain score:", round(jl.motif_score(T_naive, chain_pattern), 3))

# %% [markdown]
# ## 4. Fit from explicit starts with a stated budget
#
# SchurMO minimizes, over rotations $Q$,
#
# $$\mathcal L(Q) = \lambda\,\lVert \operatorname{upper}(Q^\top A Q)\rVert_2^2
#   + (1-\lambda)\,\lVert M \odot (Q^\top A Q)\rVert_F^2 ,$$
#
# the two penalties of section 2.
# In the first, $\operatorname{upper}(B)$ is the vector of entries of $B$
# above the diagonal, the departures from lower-triangular Schur form; the
# second collects the entries marked by the mask.
# Both penalties are soft, and the problem is nonconvex, so we run several
# independent starts and keep the restart with the lowest final loss.
#
# Everything that defines the search is set explicitly here: the seed and the
# starts drawn from it, the mask, the weight $\lambda$ and the budget.
# All of them belong in any report of a fit. The returned fit keeps the starts,
# the matrix, the mask, the weight and the solver settings, but not the seed,
# so record the seed yourself.
# The 30-second time cap is soft, applies to each restart and depends on the
# machine, so record it together with the iteration cap and the stopping
# reasons.

# %%
draw_starts = jl.seval(
    "(n, k, seed) -> (rng = Xoshiro(seed); [rand(rng, Manifolds.Rotations(n)) for _ in 1:k])"
)
solver = jl.SolverOptions(max_iterations=10_000, max_time=30.0)


def fit_chain(matrix, k=10):
    size = matrix.shape[0]
    # `lambda` is a Python keyword, so the Julia keyword argument goes through a dict.
    return jl.fit_motif(matrix, jl.chain_mask(size), **{"lambda": 0.5},
                        starts=draw_starts(size, k, SEED), solver=solver)


def selected(fit):
    """The selected restart; Julia's `nothing` arrives as None when every restart failed."""
    record = jl.selected_restart(fit)
    if record is None:
        raise RuntimeError("Every restart failed; inspect fit.restarts for their stops.")
    return record


def print_restarts(fit, loss="total"):
    """One line per restart: final loss, the solver's stop reasons and validity."""
    for r in fit.restarts:
        stops = ", ".join(str(s) for s in r.stop)
        value = getattr(r.losses, loss)
        print(f"restart {r.index:2d}  loss {value:10.4g}  stop {stops:13s}  valid {r.valid}")


fit = fit_chain(A)
best = selected(fit)

# %% [markdown]
# ## 5. Assess the fit before interpreting it
#
# Look at every restart first, not only the selected one.

# %%
print_restarts(fit)
print("selected restart:", best.index)

# %% [markdown]
# The stop column gives the solver's own reasons: `gradient_tol`, the gradient
# norm fell below an absolute tolerance; `min_stepsize`, the last step size
# fell below a threshold, which says nothing about the gradient;
# `iteration_cap` and `time_cap`, the budget ran out.
# A restart is `valid` when every quantity is finite and its basis passes the
# orthogonality and determinant checks; only valid restarts can be selected.
#
# Independent starts can end at different losses.
# Here we know the answer: the hidden chain has loss zero.
# A restart that stops on the gradient tolerance at a clearly positive loss is
# therefore not a global minimizer, although its stopping label looks the same.
# Whether it is a local minimizer is a separate question that the loss value
# does not settle.
#
# `motif_endpoint_status` adds a certification label to each restart:
# `numerical_failure` after a named numerical failure, `stopped_uncertified`
# when the objective is nonsmooth, and otherwise `smooth_stop`.
# None of them certifies a minimum; with real data, which has no known answer,
# independent bounds or known special cases are the only stronger evidence.

# %%
status = jl.motif_endpoint_status(fit)
print("certification labels:", sorted({str(s.certification) for s in status}))

# %% [markdown]
# Now the selected restart.
# Report both loss components, which are printed unweighted, not only the
# weighted total, and compare the transformed matrix with the baseline.

# %%
T_fit = np.asarray(best.T)
print("Schur residual:", f"{best.losses.schur:.2e}", "  motif residual:", f"{best.losses.motif:.2e}")
print("SchurMO chain score:", round(jl.motif_score(T_fit, chain_pattern), 3))
show([T_naive, T_fit, T0], ["naive Schur", "SchurMO", "hidden chain $T_0$"])

# %% [markdown]
# A score is only as meaningful as the pattern on which it is computed.
#
# > **Predict.** Before running the next cell: what does the naive Schur form
# > score if the pattern is the whole lower triangle instead of the chain?
#
# <details>
# <summary>Reasoning</summary>
#
# Exactly one. For a real spectrum the naive Schur form is exactly lower
# triangular, so all of its energy lies in the lower triangle, without any
# optimization.
#
# </details>

# %%
lower_triangle = np.tril(np.ones((n, n)))
print("naive Schur score on the full lower triangle:", round(jl.motif_score(T_naive, lower_triangle), 3))
print("naive Schur score on the chain:              ", round(jl.motif_score(T_naive, chain_pattern), 3))

# %% [markdown]
# A high score within a broad candidate pattern therefore says little about the
# structure we care about.
# Report the pattern, its width and the stopping reasons together with any
# score.

# %% [markdown]
# ## 6. What the recovered modes are
#
# As in section 1, each column of the fitted basis $Q$ is a mode.
# An edge between two modes is a relation between activity patterns, not a
# synapse between two neurons.
#
# With distinct real eigenvalues and a fixed ordering, an exact Schur basis is
# unique up to the sign of each mode.
# Flipping a mode's sign flips the signs of its couplings, which is why entries
# of the fitted matrix can have the opposite sign from those of $T_0$.
#
# **This check is rigged: we planted the basis, so we can test whether the fit
# recovered it.**
# The overlap $|Q^\top Q_0|$ is close to a permutation matrix exactly when each
# fitted mode matches one hidden mode up to sign.
# A zero chain loss alone need not imply this: Schur bases for different
# eigenvalue orders are rotated relative to each other, so a chain found in
# another order would not match $Q_0$.
# With real data the generating basis is unknown, and this check is not
# available.

# %%
Q_fit = np.asarray(best.Q)
overlap = np.abs(Q_fit.T @ Q0)
print("largest overlap per fitted mode:", np.round(overlap.max(axis=1), 3))
show([overlap], ["$|Q^\\top Q_0|$"], signed=False)

# %% [markdown]
# Overlaps describe the basis, not the circuit.
# To compare circuits, match each fitted mode to the planted mode it overlaps
# most, with that overlap's sign, and transform the fitted matrix into the
# planted order: this is a candidate alignment, built from the planted basis.
# Then count the planted entries that the aligned matrix recovers, and measure
# the relative weight error.
# An entry counts as found when its magnitude is at least 5% of the matrix's
# Frobenius norm.
# The raw comparison, without alignment, is shown for contrast.
# The basis residual is the distance between the overlap matrix
# $Q_0^\top \hat Q$ and the signed permutation used for the alignment.
# A small basis residual together with a small aligned weight error is
# evidence of recovery; a large residual is inconclusive, because a different
# basis can represent an equally good circuit.

# %%
def recovery_check(Q_hat, T_hat, Q_true, T_true, threshold=0.05):
    """Compare a fit with a planted circuit (basis Q_true, matrix T_true) after a candidate alignment."""
    n = T_true.shape[0]
    C = Q_true.T @ Q_hat  # rows: planted modes; columns: fitted modes
    match = np.abs(C).argmax(axis=0)
    if len(set(match)) < n:
        print("the overlaps do not match fitted and planted modes one to one; no aligned comparison")
        return
    S = np.zeros((n, n))
    S[match, np.arange(n)] = np.sign(C[match, np.arange(n)])
    planted = T_true != 0
    for label, X in [("raw", T_hat), ("aligned", S @ T_hat @ S.T)]:
        found = np.abs(X) >= threshold * np.linalg.norm(X)
        print(f"{label:8s} planted entries found {np.sum(found & planted)} of {np.sum(planted)}"
              f"   extra entries {np.sum(found & ~planted):2d}"
              f"   relative weight error {np.linalg.norm(X - T_true) / np.linalg.norm(T_true):.2e}")
    print("basis residual:", f"{np.linalg.norm(C - S):.2e}")


recovery_check(Q_fit, T_fit, Q0, T0)

# %% [markdown]
# The raw comparison fails only because fitted modes differ from planted ones
# in sign or order; after alignment the weight error is tiny, though not zero,
# matching the small positive loss of the selected restart.
# Even this accurate recovery finds 14 of the 15 planted entries: the diagonal
# entry smallest in magnitude, $-0.2$, lies below the 5% threshold.
# The threshold decides what counts as an edge, so report it with any count.

# %% [markdown]
# Interpreting the fitted representation is a separate step from fitting it.
# For linear dynamics, inputs and readouts must be transformed consistently
# with the new state coordinates.
# Deleting the small off-chain entries changes the dynamics, and that change
# needs its own validation.
# For a nonlinear network, a chain in the rotated weight matrix does not by
# itself establish equivalent dynamics, because the rotation also changes the
# coordinates of the nonlinearity.

# %% [markdown]
# ## 7. Noise leaves residuals
#
# Estimated weight matrices need not be exactly a rotated chain.
# We add a small perturbation and fit again.
# Noise can turn pairs of real eigenvalues into complex conjugate pairs, and
# the eigenvalues of a strongly non-normal matrix such as a chain can be very
# sensitive to small perturbations.
# As in section 3, inspect the spectrum before fitting.

# %%
noise_scale = 0.05
# One fixed perturbation direction, so that changing the scale changes nothing else.
noise = np.random.default_rng(SEED + 2).standard_normal((n, n))
A_noisy = A + noise_scale * noise
eigenvalues = np.linalg.eigvals(A_noisy)
print("complex eigenvalues in the noisy spectrum:", int(np.sum(np.abs(eigenvalues.imag) > 1e-10)))
fit_noisy = fit_chain(A_noisy)
print_restarts(fit_noisy)
best_noisy = selected(fit_noisy)
T_noisy = np.asarray(best_noisy.T)
print("Schur residual:", f"{best_noisy.losses.schur:.2e}", "  motif residual:", f"{best_noisy.losses.motif:.2e}")
print("chain score:", round(jl.motif_score(T_noisy, chain_pattern), 3))
show([T_noisy], ["SchurMO on the noisy matrix"])

# %% [markdown]
# The fit now trades a Schur residual against concentration in the chain, and
# both residuals should be reported with the transformed matrix.
# With complex eigenvalues no real basis makes the matrix exactly lower
# triangular, so the real Schur penalty used here must leave a residual.
# If you regard the complex pairs as part of the dynamics rather than as
# noise, `ComplexSchurPenalty` (see the README) is the alternative: it
# penalizes the first superdiagonal, where the $2\times2$ blocks of complex
# pairs sit, with a separate L1 weight.
#
# > **Tweak and observe.** Change `noise_scale` in the cell above to `0.005`
# > and then to `0.2`, rerun it, and compare the number of complex
# > eigenvalues, the restarts, the two residuals and the chain score.
# > The perturbation direction stays fixed, so only its scale changes.
#
# <details>
# <summary>What to expect</summary>
#
# The chain is strongly non-normal, so even the smaller perturbation can leave
# most or all eigenvalues complex.
# The residuals tend to grow with the noise scale, while the chain score falls
# only slowly.
# The chain score can therefore remain high despite a nonzero Schur residual and
# a nonreal spectrum, so report the component losses together with the scale of
# the input.
#
# </details>

# %% [markdown]
# # Part 2. Choosing a different search
#
# Part 1 used a **Schur motif search**: a hypothesized chain among modes in a
# near-Schur basis.
# A band hypothesis works the same way with `band_mask(n, w)` in place of
# `chain_mask(n)`.
# When the width itself is unknown, `band_search` refits over widths; the width
# it returns depends on its success threshold and restart rule and is not a
# certified minimum.
#
# Two further families answer different questions: block discovery
# (section 8) and searches without a Schur term (section 9).
# Both share the conventions of Part 1.
#
# ## 8. Block discovery: weakly coupled modules
#
# **The demonstration is rigged: we build a matrix with exactly two modules of
# four modes each, so we know the answer.**
# Within each module the dynamics are dense; between the modules there is no
# coupling until the exercise at the end of this section adds some.
# The same random rotation hides both modules.

# %%
rng_blocks = np.random.default_rng(SEED + 1)
T_modules = np.zeros((n, n))
T_modules[:4, :4] = 0.5 * rng_blocks.standard_normal((4, 4)) - 0.8 * np.eye(4)
T_modules[4:, 4:] = 0.5 * rng_blocks.standard_normal((4, 4)) - 0.4 * np.eye(4)
coupling = rng_blocks.standard_normal((4, 4))  # module 1 -> module 2, scaled below
Q_modules, R = np.linalg.qr(rng_blocks.standard_normal((n, n)))
Q_modules = Q_modules * np.sign(np.diag(R))
A_modules = Q_modules @ T_modules @ Q_modules.T
show([A_modules, T_modules], ["observed matrix", "hidden modules"])

# %% [markdown]
# For a split of an $m$-mode node after mode $k$, let the mask $L^k$ mark both
# off-diagonal blocks, the interactions between the first $k$ modes and the
# rest, in both directions.
# For each cut, `best_split` minimizes the energy between the two groups,
#
# $$\mathcal L_k(Q) = \lVert L^k \odot (Q^\top A Q)\rVert_F^2 ,$$
#
# with **no Schur term**, and then compares the cuts by the size-normalized loss
#
# $$\ell_k = \frac{m^2}{2k(m-k)}\,\frac{\mathcal L_k(Q_k)}{\lVert A\rVert_F^2} ,$$
#
# where $Q_k$ is the best rotation found for cut $k$ and $A$ is the node's
# matrix.
# It is the mean squared entry of the off-diagonal blocks over the mean squared
# entry, so cuts whose off-diagonal blocks differ in size are compared per
# entry.
# The off-diagonal blocks hold at most half of the entries, so $\ell_k$ is at
# least twice the fraction of the energy between the groups, with equality for
# a cut into halves.
# `blockify` applies that split recursively and accepts a split only when
# $\ell_k$ is below a tolerance; at the end it applies a Schur decomposition
# within each accepted block.
#
# Every setting is required and shapes the partition: the minimum block size,
# the depth limit, the loss rule and its tolerance, the size guard, and the
# starts for each candidate cut.
# We use the paper's Algorithm 3: `split_loss = :size_normalized` with
# tolerance 0.04, and the size guard `:no_legal_cut`, which stops at a node too
# small to cut (`:raw` compares the cuts by $\mathcal L_k$ itself and accepts
# by its fraction of the node's energy).
# Here `starts_for_node` returns five explicit starts for every legal cut of a
# node, so each node that is tested (not stopped by depth, size or zero
# energy) costs $5(m - 2b + 1)$ fits for size $m$ and minimum block size $b$:
# 485 at the root of a 100-mode matrix with $b = 2$.

# %%
starts_for_cuts = jl.seval("""(seed, min_size, k) -> (path, A) -> begin
    m = size(A, 1)
    rng = Xoshiro(seed)
    Dict(cut => [rand(rng, Manifolds.Rotations(m)) for _ in 1:k] for cut in min_size:(m - min_size))
end""")
# The quantity tested against the tolerance, here the normalized loss of the chosen cut.
node_loss = jl.seval("node -> get(node, :ratio, nothing)")
# Whether every candidate cut of a node produced a valid fit, and which did not.
node_comparison = jl.seval("node -> haskey(node, :split) ? "
                           "(node.split.status, node.split.failed_cuts) : nothing")


def find_modules(matrix, offblock_tol=0.04, min_size=2):
    # The starts must cover every cut that the minimum block size allows.
    result = jl.blockify(matrix, min_block_size=min_size, max_depth=2, offblock_tol=offblock_tol,
                         solver=solver, starts_for_node=starts_for_cuts(SEED, min_size, 5),
                         size_guard=jl.Symbol("no_legal_cut"), split_loss=jl.Symbol("size_normalized"))
    print("cuts after modes:", list(result.boundaries))
    for node in result.nodes:
        loss, comparison = node_loss(node), node_comparison(node)
        print(f"  node {str(tuple(node.path)):6s} size {node.size}  {str(node.outcome):15s}"
              + ("" if loss is None else f"  normalized loss {loss:.4e}")
              + ("" if comparison is None else
                 f"  cut comparison {comparison[0]}, failed cuts {list(comparison[1])}"))
    print("incomplete nodes:", result.incomplete_nodes, "  failed nodes:", result.failed_nodes)
    return result


modules = find_modules(A_modules)

# %% [markdown]
# Read the node history from the top.
# Each tested node first compares every legal cut; "complete" means every cut
# produced a valid fit, so the comparison is not missing a candidate.
# An incomplete comparison can still lead to an accepted split, which is why
# the comparison status is printed next to each outcome.
# The root split separates two groups of four with essentially zero energy
# between them.
# Each group is then tested again, and both splits are rejected: no rotation
# found divides a dense module into two weakly coupled halves within the
# tolerance.
# The second rejection is narrow, $4.0005\times10^{-2}$ against $0.04$, so a
# slightly larger tolerance would split that module into two pairs.

# %%
T_found = np.asarray(modules.T)
show([T_found, T_modules], ["blockify result", "hidden modules"])

# %% [markdown]
# The result has the planted block sizes and negligible coupling between the
# blocks, but that alone does not show that the planted groups were found.
# Because we planted them, we can compare subspaces: the cosines of the
# principal angles between a found block and the matching planted module are
# all close to one, and close to zero for the other module.
# The blocks can come out in either order.
# With real data there is no planted basis; what remains is the sizes, the
# remaining coupling, the node history and the fitted basis `modules.Q`, whose
# block subspaces can be compared across independent searches.

# %%
Q_found = np.asarray(modules.Q)
cuts = list(modules.boundaries)
if not cuts:
    print("no split accepted; nothing to compare")
for name, planted in [("module 1", Q_modules[:, :4]), ("module 2", Q_modules[:, 4:])] if cuts else []:
    cosines = np.linalg.svd(planted.T @ Q_found[:, :int(cuts[0])], compute_uv=False)
    print(f"first found block vs planted {name}: principal-angle cosines {np.round(cosines, 3)}")

# %% [markdown]
# The entries within each block of the result differ from the hidden modules.
# Each block is in real Schur form, lower triangular except for $2\times2$
# blocks where a module has complex eigenvalues, because `blockify`'s last step
# applies a Schur decomposition within it.
#
# > **Predict.** Rotate the first four modes among themselves, leaving the last
# > four fixed. Does the split loss $\mathcal L_4$ change?
#
# <details>
# <summary>Reasoning</summary>
#
# No. A rotation within the first group mixes rows and columns inside each
# block of the partition, so it moves no energy between the groups.
# The split objective therefore cannot choose axes within a module.
# `blockify`'s final Schur step picks them by convention, so the axes within a
# block, unlike the partition, are not a finding.
#
# </details>
#
# Real modules are rarely exactly decoupled.
# The returned matrix keeps whatever coupling remains between accepted blocks,
# so inspect it together with the node history, including incomplete and failed
# nodes, before calling the result block-diagonal.
#
# > **Tweak and observe.** Let module 1 drive module 2 weakly: run the next cell
# > with `strength` set to `0.05`, then `0.3`, and read the normalized loss at
# > the root against the tolerance `0.04`.
#
# <details>
# <summary>What to expect</summary>
#
# At `0.05` the split is still accepted, with a small nonzero normalized loss;
# the coupling behind it stays in the returned matrix.
# At `0.3` the loss exceeds the tolerance and no split is accepted.
# Whether weakly coupled modules count as modules is a decision encoded in the
# tolerance, so report it with the partition.
#
# </details>

# %%
strength = 0.05
T_coupled = T_modules.copy()
T_coupled[4:, :4] += strength * coupling
find_modules(Q_modules @ T_coupled @ Q_modules.T);

# %% [markdown]
# ## 9. Searches without a Schur term
#
# Sometimes no motif is hypothesized at all.
# `fit_entry_l1` minimizes the sum of the absolute values of all entries,
#
# $$\min_{Q\in O(n)} \sum_{i,j} \bigl\lvert (Q^\top A Q)_{ij} \bigr\rvert ,$$
#
# with no mask and no Schur term, to look for a sparse representation without
# a prescribed support.
# With `smoothing = :epsilon_continuation` and the solver below, it follows the
# paper's Appendix J: gradient descent on the smooth
# $\sum_{i,j} \sqrt{(Q^\top A Q)_{ij}^2 + \varepsilon^2}$ in five stages,
# $\varepsilon = 10^{-1}, \dots, 10^{-5}$, each started where the previous one
# stopped, with at most $40n$ iterations per stage.
# We apply it to the chain matrix $A$ of Part 1, with the same starts.
# Its feasible set includes both determinant components, so starts may also be
# drawn from `Manifolds.OrthogonalMatrices(n)`.

# %%
def fit_l1(matrix, k=10, solver=None):
    size = matrix.shape[0]
    if solver is None:
        # Appendix J: conjugate gradient with a zero coefficient is gradient descent, and
        # the Armijo line search backtracks; 40n iterations per stage, no time cap.
        solver = jl.SolverOptions(max_iterations=40 * size, gradient_tol=1e-8, min_stepsize=1e-10,
                                  coefficient=jl.Manopt.SteepestDescentCoefficient())
    return jl.fit_entry_l1(matrix, starts=draw_starts(size, k, SEED), solver=solver,
                           smoothing=jl.Symbol("epsilon_continuation"))


l1_fit = fit_l1(A)
best_l1 = selected(l1_fit)
T_l1 = np.asarray(best_l1.T)
print_restarts(l1_fit, loss="entry_l1")  # the L1 and stops at the end of each restart's last stage

# %% [markdown]
# The L1 is nonsmooth, and each stop describes only the last smoothed stage, so
# a stopping label says even less here than in Part 1.
# Here every restart stopped at its iteration cap, so the budget, not a
# convergence test, ended the search.
# Compare the selected fit with the planted chain and with two inexpensive
# reference bases that need no optimization: the naive Schur basis, and the
# eigenbasis of the symmetric part $(A + A^\top)/2$.
# An L1 search is worth its cost only if it improves on both.
# Lower L1 by itself does not count entries, so `sparsity_metrics` also counts
# entries above a threshold relative to the Frobenius norm, and reports the
# energy they retain.
# There is no default threshold; you have to choose one, and report it.

# %%
_, V_sym = np.linalg.eigh((A + A.T) / 2)
T_sym = V_sym.T @ A @ V_sym
for name, matrix in [("observed A", A), ("planted chain T0", T0), ("naive Schur", T_naive),
                     ("symmetric part", T_sym), ("L1 fit", T_l1)]:
    metrics = jl.sparsity_metrics(matrix, thresholds=[0.05])
    print(f"{name:17s} L1 {metrics.entry_l1:7.3f}   entries >= 5%: {metrics.counts[0]:2d}"
          f"   energy retained {metrics.retained[0]:.3f}")
show([T_l1, T0], ["L1 fit", "planted chain $T_0$"])

# %% [markdown]
# Because the input is synthetic, we can also run the recovery check of
# section 6 on the L1 fit.

# %%
Q_l1 = np.asarray(best_l1.Q)
print("largest overlap with the planted modes:", np.round(np.abs(Q_l1.T @ Q0).max(axis=1), 2))
recovery_check(Q_l1, T_l1, Q0, T0)

# %% [markdown]
# Here the L1 fit improves on both reference bases in L1 and in the count of
# entries above 5%, but its L1 stays slightly above the planted chain's, so the
# search fell short of a representation we know exists.
# Its modes are mixtures of the planted ones: the basis residual is large, and
# after alignment the fit misses planted entries, adds an extra one and keeps a
# sizable weight error.
# A large basis residual alone would be inconclusive, since another basis can
# represent an equally sparse circuit; here the aligned errors show that this
# fit is not the planted chain.
# On other inputs, an L1 search can also find representations with *lower* L1
# than the planted circuit.
# Either way, the L1 value alone does not establish that a circuit was
# recovered.
#
# > **Tweak and observe.** Change the L1 cell to
# > `l1_fit = fit_l1(A, solver=solver)`, the conjugate-gradient settings of
# > Part 1 (up to 10,000 iterations per stage), and rerun it and the two code
# > cells after it: the comparison with the reference bases and the recovery
# > check.
#
# <details>
# <summary>What to expect</summary>
#
# The restarts now stop on the step size, nine of ten at the planted chain's
# L1 of 15.624, and the recovery check finds 14 of the 15 planted entries with
# a small weight error and basis residual.
# Changing the optimizer closes almost all of the gap, but not all of it: at
# $\varepsilon = 10^{-5}$ the smoothed loss ranks these fits slightly below the
# planted chain (15.62488 against 15.62495), although their L1 is slightly
# above it (15.62449 against 15.62446), so the smoothing itself can contribute
# to the remaining difference.
# Either way, check whether a fit's stops are budget stops before interpreting
# it.
#
# </details>
#
# To order the original neurons on a ring rather than rotate them, see
# `fit_epg` in the README; its ring assumption and penalty weights have no
# defaults and do not transfer to an unrelated network without justification.

# %% [markdown]
# ## You can now
#
# choose a search from the question you are asking, fit it from explicit
# starts with a stated budget, read its restarts, residuals and scores, check a
# recovered basis or partition against a known one, and say what the fit does
# not establish.
#
# > **Your own matrix.** Load a real weight matrix `W` of your own as a NumPy
# > array, with targets in rows and sources in columns.
# > Decide first which question you are asking: a chain or band among modes
# > (`fit_chain(W)`, or `jl.band_mask(size, w)` in place of
# > `jl.chain_mask(size)` in `fit_chain`), weakly coupled modules
# > (`find_modules(W, min_size=...)`), or a sparse representation
# > (`fit_l1(W)`).
# > Build any scoring pattern for `W.shape[0]` rather than `n`.
# > `recovery_check` and the subspace comparison of section 8 need a planted
# > basis, so they apply only to synthetic matrices; for your own calibration
# > matrix, pass its planted basis and matrix to `recovery_check`.
# > Before interpreting any fit, inspect the spectrum as in section 3, record
# > any rescaling, and calibrate on a synthetic matrix of the same size, scale
# > and noise whose generating basis you keep.
# > Rescaling `W` by a positive constant leaves the minimizers of the chain and
# > band objectives with the default real Schur penalty, the block objective
# > and the L1 objective unchanged, but the solver's gradient tolerance and the
# > smoothing levels of `fit_l1` are absolute, so the same settings can stop at
# > a different point.
# > For `fit_epg` with a positive basis-sparsity weight, rescaling changes the
# > balance between its penalties and can change its minimizers.
#
# ## Where to go next
#
# - The package README covers installation, conventions, the paper's settings
#   for each search and their usage.
# - The docstrings state the search rules of `band_search`, `best_split`,
#   `blockify` and the smoothed L1 search.
# - The replication report, in preparation, will hold the numerical evidence;
#   the numbers in this tutorial come from its own outputs.
