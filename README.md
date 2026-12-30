# <img src="figures/logo.svg" width="400" alt="SchurMOReplication.jl">

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25779125.svg)](https://doi.org/10.5281/zenodo.25779125)

> Written primarily by AI under human direction: Claude Opus 5.5 (drafted, revised);
> GPT-6.3-Astra (reviewed, revised, figures). 2026-12-30.

SchurMOReplication.jl is an independent Julia replication of SchurMO
(Schur Manifold Optimization), the method of Alexander Lanine,
Liana Akobian and N Alex Cayco Gajic,
*Learning interpretable Schur forms of recurrent weight matrices*, NeurIPS 2026,
[arXiv:2612.02840](https://arxiv.org/abs/2612.02840).
SchurMO searches over orthogonal bases `Q` for a transformed matrix
`T = Q' * A * Q` that is close to a Schur form with a prescribed motif, such as
a chain, a band or weakly coupled modules.

<a href="figures/visual-abstract-readme.pdf">
  <picture>
    <source media="(max-width: 650px)" srcset="figures/visual-abstract-readme-narrow.png">
    <img src="figures/visual-abstract-readme.png"
         alt="One synthetic matrix in three bases. The input is dense. The lower Schur form still has links that skip modes. The chain fit concentrates the weight on the diagonal and first subdiagonal.">
  </picture>
</a>

Dark squares mark entries off the chain.
Color shows position, regardless of sign.
In the [12-mode example](#usage), these entries account for **37.4%** of
the squared weight in the input, **10.4%** in the default lower Schur basis
and **below 0.001%** in the fitted basis.
The lower Schur form still allows links that skip modes.

Read down the first column of the fitted matrix.
`T[1, 1]` gives mode 1's self-interaction, and `T[2, 1]` links mode 1 to mode 2.
Imagine the 12 input variables are neurons.
Then `A[2, 1]` gives the weight from neuron 1 to neuron 2.
In this example each mode mixes all 12 neurons,
so `T[2, 1]` combines **all 144 weights**.
The [sign of this mode link](figures/README.md#what-does-one-arrow-tell-us) can flip
while every weight in `A` stays the same.
One positive link in `T` cannot identify an excitatory synapse.

[Rotate two axes (18 s, MP4)](figures/rotation.mp4?raw=true)
| [Fit and interpret a chain (1 min 27 s, MP4)](figures/hidden-chain.mp4?raw=true)
| [Rebuild the visuals](figures/)

<details>
<summary>How can a rotation make a link disappear? (looping GIF)</summary>

Follow the two arrows that form the columns of `Q`.
As they turn, the dashed segment and the dark square on the right shrink together.
Both measure the backward link from mode 2 to mode 1.

![The left Hinton diagram holds A fixed. After the two basis vectors turn clockwise by 45 degrees, A sends q2 along its own axis. The top right square in T and the return arrow disappear. The forward link remains.](figures/rotation.gif)

</details>

<details>
<summary>What does a link in the fitted chain mean? (looping GIF)</summary>

At 0:27, compare row 2, column 1 in the input and the fitted chain.
At 1:13, follow neuron 5 through the first link.
Reversing the sign of mode 1 flips both the neuron's weight and the link.
The two changes cancel.
The sign of a mode link alone cannot tell us whether a synapse is excitatory.

![SchurMO fits a chain while keeping the input fixed. The first mode link sums 144 signed contributions. Reversing modes 1 and 3 changes the signs of both arrows shown. Neuron 5 sends the same contribution through the first link either way.](figures/hidden-chain.gif)

</details>

This is not the authors' code. The NeurIPS camera-ready version of the paper
names `github.com/caycogajiclab/SchurMO_paper` as its code repository (the
link is commented out in the arXiv v1 source); it was not public when we last
checked (2026-12-28). We wrote this package from the paper's text.
Section, appendix, algorithm and table numbers in this repository refer to
arXiv:2612.02840v1.

The package provides:

- `fit_motif`: SchurMO's combined Schur and motif objective over SO(n)
  (Sec. 3.2), with the real-spectrum Schur penalty or an explicit
  complex-eigenvalue penalty;
- `band_search`: bandwidth search (Appendix B.1, Algorithm 1);
- `best_split` and `blockify`: block discovery (Appendix B.2, Algorithms 2-3);
- `lower_schur`, `greedy_schur` and `greedy_schur_blocks`: the naive and greedy
  Schur baselines (Sec. 4, Appendix C);
- `fit_entry_l1` and `sparsity_metrics`: the entrywise L1 search without a
  motif (Appendix J);
- `fit_epg`, `load_epg_raw` and `greedy_permutation`: the connectomics
  objective, its data loader and permutation rounding (Sec. 5.2, Appendix F);
- `PyManoptAdaptiveLinesearch`, `PyManoptBacktrackingLinesearch` and
  `LieIdentityTransport`: ports of the line searches and vector transport of
  PyManopt 2.2.1, the optimizer the paper names (Appendix D).

The replication is written up in two documents, whose sources are in
[report/](report/) and whose PDFs are attached to each
[release](https://github.com/memming/SchurMOReplication.jl/releases): the
report, *SchurMO: Method, Interpretation, and Replication*, says what SchurMO
does, what our experiments show and how to use this package; the technical
record holds the extraction, proofs, audits and every numerical observation
behind it, including a comparison with the paper's figures and a speed
comparison with PyManopt 2.2.1. The experiment runners and their outputs are
not yet part of this repository.

## Matching the paper

Every search takes its rules as required arguments, so a call states which
reading of the paper it uses.
The paper's settings are:

| Search | Arguments that follow the paper | Source |
| --- | --- | --- |
| All Riemannian fits | the PyManopt profile of `SolverOptions` (below the table); `gradient_tol = 1e-8` (Tables D1-D3, F1); `min_stepsize = 1e-10` (Tables D1-D2); `max_iterations` from the table of the experiment | Appendix D, Tables D1-D3, F1 |
| `greedy_schur`, `greedy_schur_blocks` | `neighborhood = :all_swaps`; ten orders for the scaling and noise experiments | Algorithms 4-5, Table D1 |
| `band_search` | `traversal = :source_trace`, `beta_min = 1`, `beta_max = fld(n, 2)`; 2 starts at the widths visited while bracketing, 5 while bisecting; a width succeeds when a restart reaches motif score 0.995, on a support the paper does not state (see below) | Algorithm 1, Table D2 |
| `best_split`, `blockify` | `split_loss = :size_normalized`, `size_guard = :no_legal_cut`, `offblock_tol = 0.04`, `min_block_size = 5`, `max_depth = 10`, 20 starts per cut | Algorithms 2-3, Table D3 |
| `fit_entry_l1` | `smoothing = :epsilon_continuation`; steepest descent with backtracking, `max_iterations = 40n` per stage (the tolerances are not stated) | Appendix J, Table J1 |

The paper names PyManopt 2.2.1 (Appendix D). Its conjugate gradient is built
from the ports:

```julia
using SchurMOReplication
import Manifolds, Manopt
t = LieIdentityTransport()
pymanopt_cg(; kw...) = SolverOptions(; gradient_tol = 1e-8, min_stepsize = 1e-10, kw...,
    stepsize = PyManoptAdaptiveLinesearch(; retraction_method = Manifolds.QRRetraction()),
    vector_transport_method = t,
    coefficient = Manopt.HestenesStiefelCoefficient(; vector_transport_method = t))
paper_solver = pymanopt_cg(max_iterations = 50_000)
```

and its steepest descent (Appendix J) replaces the coefficient with
`Manopt.SteepestDescentCoefficient()` and the line search with
`PyManoptBacktrackingLinesearch(; retraction_method = Manifolds.QRRetraction())`.

The earlier rules of this implementation remain selectable:
`neighborhood = :adjacent_swaps`, `split_loss = :raw`,
`size_guard = :at_most_one_cut`, `traversal = :boundary_repaired` and
`smoothing = :none`.

Settings the paper does not state are our choices and are documented in the
docstrings. The main ones:

- The default `SolverOptions()` uses Manopt.jl's Armijo line search and a
  projection transport. The line search changes which endpoints the restarts
  reach, not only how fast they get there: neither line search was better on
  every problem we ran, and the PyManopt one stops early on the step-size
  threshold more often. Use the PyManopt profile to compare with the paper.
  It still differs from PyManopt in four documented details (iteration
  counting, one extra steepest-descent step, the iterate after a rejected
  step, and no gradient test at the start, so a start that already meets
  `gradient_tol` takes a step); see the `SolverOptions` docstring.
- `SolverOptions(gradient_conversion = :pymanopt)`, the default since
  2026-12-30, forms the Riemannian gradient as PyManopt does, `skew(Q' G)`;
  `:manifolds` keeps the earlier Manifolds.jl conversion, `skew(Q \ G)`, and
  reproduces results of earlier versions. The two agree for orthogonal `Q`
  but differ at roundoff, so long trajectories can part.
- `band_search`'s `loss_tol` is a loss threshold; `band_score_loss_tol`
  converts the paper's motif-score threshold, exactly at `lambda = 0.5` with
  the real Schur penalty. That loss test scores a width on the candidate band.
  The paper does not state whether it scores the candidate band or a known
  true support; the `succeeds` keyword replaces the loss test with a test of
  the caller's choice. Our comparison with the paper scores the true support
  (example under Usage); the two readings can return different widths.
- The paper chooses the angle of each 2x2 block of `greedy_schur_blocks` by
  a grid search over [0, pi) (Appendix C); the grid resolution, the coordinate
  passes over the blocks and their stopping rule are our choices.
- The complex-chain objective penalizes the first superdiagonal by absolute
  value (Table D1 weight 1). The paper does not say how its optimizer treats
  this nonsmooth term; this package uses the subgradient with `sign(0) = 0`
  and labels such stops uncertified.
- `fit_epg` fits whatever matrix it is given; the paper does not state the
  scaling of its EPG input.

## Installation

Julia 1.12 (tested with 1.12.6). The package is not registered.
From a clone of this repository:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

`Manifest.toml` pins every package dependency; the test-only SafeTestsets is
resolved when the tests run. To use the package from another
environment, run `Pkg.develop(path = "/path/to/SchurMOReplication.jl")` there,
and add Manifolds and Manopt to that environment for the examples below.

### Precompilation and the first fit

Precompile once after installing; otherwise the first `using SchurMOReplication`
does it, which can take several minutes:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

Precompilation caches the packages, not the solver specialized for your problem.
The first fit in a Julia session compiles it, about ten seconds on our benchmark
machine after about five seconds of `using SchurMOReplication`, and a fit at a
new size `n` compiles part of it again, because `Manifolds.Rotations(n)` carries
`n` in its type. Later fits with the same size and solver type run without that
cost. So:

- Fit many matrices in one long-lived session (the REPL, a notebook, or one
  script that loops over the inputs) rather than one Julia process per fit; for
  a few small fits, the start of a fresh process takes longer than the fits.
- Before timing fits, warm up with a short fit at the same size and solver
  type. Changing only `max_iterations` keeps the type:

  ```julia
  fit_motif(A, M; lambda = 0.5, starts = starts[1:1],
      solver = pymanopt_cg(max_iterations = 5))    # compiles; result discarded
  fit = fit_motif(A, M; lambda = 0.5, starts, solver = pymanopt_cg(max_iterations = 50_000))
  ```

  (`pymanopt_cg` as defined under Matching the paper.)
- For many short processes, such as a cluster array job, a custom system image
  built with PackageCompiler.jl from a script that runs one fit can include this
  compilation; we have not tested that with this package.

## Conventions

<a href="figures/motif-masks.pdf">
  <picture>
    <source media="(max-width: 650px)" srcset="figures/motif-masks-narrow.png">
    <img src="figures/motif-masks.png"
         alt="For a real spectrum the Schur term penalizes the strict upper triangle. The chain and width-two band masks penalize entries below their respective bands. The module split penalizes only links between groups, in both directions.">
  </picture>
</a>

Arrows show unpenalized links between modes.
All three motifs also leave self-interactions unpenalized.
A slash marks the real Schur penalty and a cross marks the motif penalty.

- Lower Schur form throughout: `A = Q * T * Q'` with `T` lower
  (quasi-)triangular. Inputs are real square matrices with targets in rows
  and sources in columns; transpose data stored the other way.
- Masks mark entries of `T` to penalize, not entries to keep.
  `chain_mask(n)` and `band_mask(n, beta)` penalize the entries below the first
  or `beta`-th subdiagonal.
  For a real spectrum, the Schur term penalizes the strict upper triangle.
  Both penalties are soft, so penalized entries can remain nonzero.
- Pass `A` as a dense `Matrix{Float64}` of moderate scale. The Schur and motif
  losses are sums of squared entries, so integer inputs can overflow, and so
  can entries larger than about 1e150 in `Float64`; the evaluation functions
  (`motif_losses`, `motif_score` and the gradients) assume the same.
  Absolute-value terms (the complex penalty's superdiagonal term, entrywise
  L1) grow linearly with the scale of `A`, and the EPG sparsity term does not
  depend on it, so rescaling `A` changes the balance of mixed objectives.
- Every fit takes explicit starts: an ordered collection of dense
  `Matrix{Float64}` `n`-by-`n` rotation matrices (`fit_entry_l1` also accepts
  determinant -1). The package never draws random numbers; generate starts
  with an explicit RNG.
- Every fit takes explicit solver settings (`SolverOptions`); keep them with
  the results. `gradient_tol` is absolute, so its effect depends on the scale
  of `A`. `max_time` is a cap in seconds per solve, checked between
  iterations: per restart, or per stage of `fit_entry_l1`'s continuation.
- Every restart is recorded, including numerical failures, and the valid
  restart with the lowest final loss is selected (`fit_epg` selects by the
  rounded off-band loss instead; see below). No stop label
  (`:gradient_tol`, `:min_stepsize`, `:iteration_cap`, `:time_cap`) certifies
  a minimum.

## Usage

The examples below share this setup:

```julia
using SchurMOReplication, LinearAlgebra, Random
import Manifolds, Manopt

rng = Xoshiro(20261228)
draw(m, k) = [rand(rng, Manifolds.Rotations(m)) for _ in 1:k]
solver = SolverOptions(max_iterations = 10_000, max_time = 30.0)

# A: a real n x n Matrix{Float64}, targets in rows; the module examples need n >= 10.
# To try the examples, hide a 12-mode chain T_true in a random basis:
T_true = diagm(0 => -collect(range(0.2, 2.4; length = 12)), -1 => ones(11))
Q_true = only(draw(12, 1))
A = Q_true * T_true * Q_true'
n = size(A, 1)
```

Report the seed, starts, mask, weights and solver settings with every result.
A fit keeps its own copies of its starts, matrix and mask, so later changes to
the input arrays do not affect it. It also keeps the weight and solver
settings, but not the seed that drew the starts, so record the seed yourself.
These settings are a starting point, not universal values; pass
`paper_solver` from "Matching the paper" to follow the paper's optimizer.

### Chain and band motifs: `fit_motif`

```julia
fit = fit_motif(A, chain_mask(n); lambda = 0.5, starts = draw(n, 20), solver)
r = selected_restart(fit)          # nothing when every restart failed
r.losses                           # (schur, motif, total)
r.T, r.Q, r.stop, r.valid
motif_endpoint_status(fit)         # validity, raw stops and certification label per restart
```

`lambda` weights the Schur term and `1 - lambda` the motif term; the paper
uses `lambda = 0.5` for chains and bands.
For a band of width `beta`, pass `band_mask(n, beta)`.
`motif_score(T_hat, T_true)` gives the fraction of the energy of `T_hat` on the
support of a known `T_true` (Sec. 4, Appendix D.1).
For a spectrum with complex eigenvalues, pass
`schur_penalty = ComplexSchurPenalty(first_superdiag_weight = w)` with an
explicit weight `w`; it penalizes the first superdiagonal by absolute value,
inside the `lambda`-weighted Schur term.

### Baselines: `lower_schur`, `greedy_schur`, `greedy_schur_blocks`

```julia
naive = lower_schur(A)             # LAPACK real Schur in the lower convention: (Q, T)
g = greedy_schur(A, chain_mask(n); orders = [randperm(rng, n) for _ in 1:10],
    max_sweeps = 100, neighborhood = :all_swaps)
g.restarts[g.selected].motif_loss
```

`greedy_schur` reorders Schur forms with distinct real eigenvalues; `orders`
are permutations relative to the LAPACK order after its conversion to the
lower convention, which reverses it.
For 1x1 and 2x2 blocks, give block orders over the `m` Schur blocks (one per
real eigenvalue or complex pair) and an angle grid for the 2x2 blocks:

```julia
m = n - count(x -> imag(x) > 0, eigvals(A))
gb = greedy_schur_blocks(A, chain_mask(n); block_orders = [randperm(rng, m) for _ in 1:10],
    angle_grid = [k * pi / 16 for k in 0:15], max_sweeps = 100, max_angle_sweeps = 10,
    neighborhood = :all_swaps)
```

Both return `(status, selected, restarts)`, and `greedy_schur_blocks` also a
`profile` of its angle search; every record keeps its stop
reason, loss history and validity checks.

### Bandwidth: `band_search`

```julia
beta_max = fld(n, 2)               # the paper's experiments search [1, floor(n/2)]
# Bracketing visits the powers of two, bisection the other widths (Table D2).
starts_by_width = Dict(beta => draw(n, ispow2(beta) ? 2 : 5) for beta in 1:beta_max)
b = band_search(A; beta_min = 1, beta_max, loss_tol = band_score_loss_tol(A, 0.995),
    lambda = 0.5, solver, starts_by_width, require_successes = 1, traversal = :source_trace)
b.status, b.beta, b.evaluations

# Our comparison with the paper instead scores each restart on the support of the
# generating matrix T_true (for noise-free A; use the noise-free matrix otherwise).
b_true = band_search(A; beta_min = 1, beta_max, loss_tol = band_score_loss_tol(A, 0.995),
    lambda = 0.5, solver, starts_by_width, require_successes = 1, traversal = :source_trace,
    succeeds = (beta, r) -> motif_score(r.T, T_true) >= 0.995)
```

A width succeeds when at least `require_successes` valid restarts reach a
combined loss at most `loss_tol`, an absolute threshold in units of `A^2`, or,
given `succeeds`, pass that test.
`:source_trace` follows Algorithm 1 as written, which can skip `beta_max`;
`:boundary_repaired` also evaluates `beta_max` once when the doubling phase
passes it without visiting it and without a success.
The returned width is a searched successful width, not a certified minimum,
and `b.evaluations` keeps every fit.
Each evaluation's `successful_restarts` lists the restarts that passed the test;
with `succeeds`, the restart selected by lowest loss need not be one of them.

### Modules: `best_split` and `blockify`

```julia
cut_starts(m, min_size) = Dict(k => draw(m, 20) for k in min_size:(m - min_size))
s = best_split(A; min_block_size = 5, starts_by_split = cut_starts(n, 5), solver,
    split_loss = :size_normalized)
s.status, s.cut, s.loss

blk = blockify(A; min_block_size = 5, max_depth = 10, offblock_tol = 0.04, solver,
    starts_for_node = (path, B) -> cut_starts(size(B, 1), 5),
    size_guard = :no_legal_cut, split_loss = :size_normalized)
blk.T, blk.blocks, blk.nodes, blk.incomplete_nodes, blk.failed_nodes
```

The split objective penalizes the interactions between two groups of modes, in
both directions, with no Schur term.
With `split_loss = :size_normalized`, cuts are compared, and splits accepted
below `offblock_tol`, by the mean squared off-block entry over the mean
squared entry of the node.
Accepted splits keep their cross-block residuals in `blk.T`, and each final
block is put in Schur form by convention, so the axes within a block are not
a finding.
Read `blk.nodes`, including incomplete and failed nodes, before treating the
result as block-diagonal.

### Sparse representations: `fit_entry_l1`

```julia
# Steepest descent, 40n iterations per stage, as in Appendix J.
sd = SolverOptions(max_iterations = 40n, gradient_tol = 1e-8, min_stepsize = 1e-10,
    coefficient = Manopt.SteepestDescentCoefficient())
l1 = fit_entry_l1(A; starts = draw(n, 10), solver = sd, smoothing = :epsilon_continuation)
r = selected_restart(l1)
r.losses.entry_l1                                   # exact L1 of the last stage's endpoint
sparsity_metrics(r.T; thresholds = [0.01, 0.05])   # relative to norm(T); no default
```

`:epsilon_continuation` minimizes the smoothed L1 in five warm-started stages
(eps from 1e-1 to 1e-5) and selects by the exact L1; `:none` minimizes the
exact L1 directly.
Starts may also come from `Manifolds.OrthogonalMatrices(n)`.
Every stop is uncertified.
Compare the result with inexpensive references such as the naive Schur basis
and the eigenbasis of `(A + A') / 2`; a lower L1 value alone does not show
that an underlying circuit was recovered.

### Ring ordering of neurons: `fit_epg`

With the EPG data described below:

```julia
neurons_csv = "traced-neurons.csv"                 # paths to the two extracted files
connections_csv = "traced-total-connections.csv"
verify_epg_export(neurons_csv, connections_csv)    # SHA256 of both files
raw = load_epg_raw(neurons_csv, connections_csv)   # raw counts, body-ID order
A = Float64.(raw.weights)
n = size(A, 1)                                     # 46
mask = circular_band_mask(n, 4)
epg = fit_epg(A, mask; lambda_neg = 0.25, lambda_sparse = 0.75, starts = draw(n, 50),
    solver = SolverOptions(max_iterations = 25_000))
p = epg.endpoints[epg.selected].permutation        # A[p, p] is the recovered order
groups = [findall(==(g), raw.ring_groups) for g in 1:16]
cyclic_kendall_error(groups, p).error
epg_givens_probe(A, mask, 0.25, 0.75, selected_restart(epg).Q; zero_tol = 1e-10, margin = 1e-8)
```

The weights, mask, restart count and iteration cap are those of Table F1.
`fit_epg` selects among restarts by the rounded off-band energy;
the anatomical ring groups enter only the evaluation.
`cyclic_kendall_error` is this replication's evaluation, not the paper's.
`epg_givens_probe` is a directional diagnostic of a fitted basis, not a
stationarity certificate.

### EPG connectivity data

Appendix F uses the hemibrain v1.2 export in
[Zenodo record 16618353](https://zenodo.org/records/16618353)
(Beiran and Litwin-Kumar; CC BY 4.0), which is not redistributed here.
Download `Code_NN.zip` (238,065,135 bytes; SHA256
`0285afe649bd76f87c461ca2d02e7b4d1ee3ae0638fd609c0ac65f603acdf758`) and extract
`Code_NN/Data/Figure5/exported-traced-adjacencies-v1.2/`:

| File | Contents | SHA256 |
| --- | --- | --- |
| `traced-neurons.csv` | 21,739 neurons; `bodyId,type,instance` | `d07c1cac648c12d8135786996ac55de5a2b63d605cd6a24c5ce366224172c825` |
| `traced-total-connections.csv` | 3,550,403 directed connections; `bodyId_pre,bodyId_post,weight` | `1b954eb5b73e8ca8a650323e2a41a079b12d6fb2e92e3b5127f727785741742e` |

`load_epg_raw` keeps the cells with `type == "EPG"` exactly and every directed
connection among them: 46 neurons, 750 nonzero directed pairs, 7,980 synapses,
maximum pair weight 72, no duplicate pairs and no self-loops.
The ring groups follow the connconstr teacher script
([commit f5f397b8](https://github.com/emebeiran/connconstr/blob/f5f397b88f8dd5c2a5c13558ce6039194a284586/nn_fig5_drosophilaCx_teacher.py#L430)):
16 groups of sizes 2,2,4,2,3,3,3,3,3,3,3,3,3,3,2,4, each exactly one instance
label, in the order whose labels end in
`R1,L1,R8,L2,R7,L3,R6,L4,R5,L5,R4,L6,R3,L7,R2,L8`.
The order within a group is unresolved, so the groups form a weak order.
The teacher script's substring selector also matches four `EPGt` cells;
they are not part of the 46-neuron input.

## Tests

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

The suite is deliberately small: known-answer and exact-certificate tests of
the public calls, and a check of the PyManopt port against a committed
PyManopt 2.2.1 trajectory; 1,391 assertions in about a minute once the
dependencies are precompiled.

## Examples

`examples/` reconstructs the two-neuron and rotated-chain models of
Goldman (2009), with their analytic responses; see
[examples/README.md](examples/README.md).

## Tutorial

`tutorial/schurmo_tutorial.ipynb` walks through a hidden chain step by step,
then block discovery and the L1 search, calling this package from Python
through `juliacall`.
It needs [uv](https://docs.astral.sh/uv/). From `tutorial/`, run once

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
uv sync
```

and open it with `uv run --with jupyterlab jupyter lab`.
To run the tutorial headless:

```sh
MPLBACKEND=Agg uv run python -W "ignore:FigureCanvasAgg is non-interactive" schurmo_tutorial.py
```

`juliacall` chooses a Julia installation itself, which may be newer than the
1.12.6 recorded in `tutorial/Manifest.toml`; printed values can differ between
Julia versions, and the numbers quoted in the tutorial text come from 1.12.6.
To pin it, set `PYTHON_JULIAPKG_EXE` to the path of the Julia 1.12.6 executable.

To change the tutorial, edit `schurmo_tutorial.py`, the paired source, and
regenerate the notebook with `uv run jupytext --sync schurmo_tutorial.py`.
Before committing, also run `uv run nbstripout --install` once:
`.gitattributes` routes notebooks through the `nbstripout` filter, but the
filter itself lives in each clone's `.git/config`, and without it notebook
outputs would be committed.

## Citing

If you use this package, cite both works: the SchurMO paper for the method,
and this replication for the implementation, with the version you used (the
release tag; `version` in `Project.toml`). GitHub's "Cite this repository"
button reads the same information from [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{Lanine2026SchurMO,
  author    = {Lanine, Alexander and Akobian, Liana and Cayco Gajic, N Alex},
  title     = {Learning interpretable {Schur} forms of recurrent weight matrices},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems (NeurIPS 2026)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=8gcHRPsjr5},
  eprint    = {2612.02840},
  archivePrefix = {arXiv}
}

@software{Park2026SchurMOReplication,
  author  = {Park, Il Memming},
  title   = {{SchurMOReplication.jl}: an independent {Julia} replication of {SchurMO}},
  year    = {2026},
  version = {0.2.1},
  doi     = {10.5281/zenodo.25780836},
  url     = {https://github.com/memming/SchurMOReplication.jl},
  license = {MIT},
  note    = {Not the authors' code}
}
```

The DOI above is that of version 0.2.1 on Zenodo; for another version, use its
own DOI, listed under the concept DOI
[10.5281/zenodo.25779125](https://doi.org/10.5281/zenodo.25779125), which
always resolves to the latest version. `@software` is a biblatex entry type;
with a BibTeX style that lacks it, use `@misc` with the same fields and put the
version in `note`. For example: "We used SchurMOReplication.jl v0.2.1 (Park,
2026), an independent implementation of SchurMO (Lanine et al., 2026)."

## License

The code is released under the MIT License (see [LICENSE](LICENSE)).
The PyManopt line-search and transport ports carry PyManopt's BSD 3-Clause
notice (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
The report and the technical record (`report/`) are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); `report/catniplab.sty`
and `report/math_preamble.tex` are copies of the lab's LaTeX style files.
For citation, see [Citing](#citing).
