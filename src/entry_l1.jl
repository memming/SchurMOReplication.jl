# fit_entry_l1: the entrywise L1 sparsification objective of the paper's Appendix J
# (Hypothesis-Free Search, arXiv:2612.02840v1), min over orthogonal Q of ||Q' A Q||_1.
# It minimizes sum(abs, Q' * A * Q) over O(n), with no Schur term, mask, negativity
# term or L1 penalty on Q, through the private restart driver of fit.jl. Selection is
# by final loss only; no motif, rounding, ground truth or anatomy enters the fit.
# `smoothing = :epsilon_continuation` follows the paper: it minimizes the smooth
# surrogate sum(sqrt.(T.^2 .+ eps^2)) in five warm-started stages,
# eps = 1e-1, ..., 1e-5, and selects by the exact L1 of the last stage.
# `smoothing = :none` minimizes the exact nonsmooth objective directly, with the chosen
# subgradient sign(0) = 0. A column sign flip preserves every abs(T_ij), so O(n) and
# SO(n) attain the same values.
# sparsity_metrics is a separate pure evaluation; recovery alignment is not part of
# the package.

"""
    EntryL1Objective(A)

Validated entrywise L1 objective `sum(abs, Q' * A * Q)` for a square, finite, real `A`.
"""
struct EntryL1Objective{TA <: AbstractMatrix}
    A::TA
    function EntryL1Objective(A::TA) where {TA <: AbstractMatrix}
        eltype(A) <: Real || throw(ArgumentError(
            "A must have real entries, got element type $(eltype(A))"))
        size(A, 1) == size(A, 2) || throw(ArgumentError("A must be square, got size $(size(A))"))
        all(isfinite, A) || throw(ArgumentError("A must have only finite entries"))
        return new{TA}(A)
    end
end

"""
    entry_l1_losses(A, Q)

Entrywise L1 norm of `T = Q' * A * Q`, all entries including the diagonal:
`(entry_l1 = sum(abs, T), total = entry_l1)`. Evaluated in floating point (integer
inputs are promoted first) as written for any square `Q`; orthogonality is not
checked here.
"""
entry_l1_losses(A, Q) = (Qf = float(Q); __entry_l1_losses(Qf' * (A * Qf)))

# The one loss formula, shared by the cost kernel and the endpoint record so that
# both give identical values on the same T.
function __entry_l1_losses(T)
    l1 = sum(t -> abs(float(t)), T)
    return (entry_l1 = l1, total = l1)
end

"""
    entry_l1_egrad(A, Q)

Ambient gradient of `entry_l1_losses(A, Q).total` with respect to `Q`:
`A * Q * S' + A' * Q * S` with `S = sign.(T)`, `T = Q' * A * Q`. Where an entry of
`T` is zero, `S` uses `sign(0) = 0`: the result is then a chosen ambient subgradient,
not necessarily a derivative, and its directional slope can be smaller than the one-sided
derivative. Integer inputs are promoted to floating point first.
"""
function entry_l1_egrad(A, Q)
    Qf = float(Q)
    AQ = A * Qf
    S = sign.(Qf' * AQ)
    return AQ * S' + A' * (Qf * S)
end

# Allocation-free kernels on MotifWorkspace through its shared forward and pullback
# products (motif.jl); GT holds the chosen subgradient sign.(T), sign(0) = 0.
function __entry_l1_cost!(workspace::MotifWorkspace, A, Q)
    __similarity!(workspace, A, Q)
    workspace.cost_evaluations[] += 1
    return __entry_l1_losses(workspace.T).total
end

# Writes the ambient gradient into G (G must not alias Q or a workspace buffer).
function __entry_l1_egrad!(G, workspace::MotifWorkspace, A, Q)
    __similarity!(workspace, A, Q)
    workspace.GT .= sign.(workspace.T)
    __pullback!(G, workspace, A, Q)
    workspace.gradient_evaluations[] += 1
    return G
end

# Entrywise-L1 methods of the private driver interface (fit.jl).
__nonsmooth(::EntryL1Objective) = true
__workspace(::EntryL1Objective, Q) = MotifWorkspace(Q)
__cost!(workspace, o::EntryL1Objective, Q) = __entry_l1_cost!(workspace, o.A, Q)
__egrad!(G, workspace, o::EntryL1Objective, Q) = __entry_l1_egrad!(G, workspace, o.A, Q)
__endpoint_losses(::EntryL1Objective, T, Q) = __entry_l1_losses(T)
__egrad(o::EntryL1Objective, Q) = entry_l1_egrad(o.A, Q)

"""
    SmoothedEntryL1Objective(A, epsilon)

Validated smoothed entrywise L1 objective `L_eps(Q) = sum(sqrt.(T.^2 .+ epsilon^2))`,
`T = Q' * A * Q`, for an `A` that `EntryL1Objective` accepts and a finite `epsilon > 0`.
It is smooth, with ambient gradient `A * Q * S' + A' * Q * S`,
`S = T ./ sqrt.(T.^2 .+ epsilon^2)` (the pullback of `entry_l1_egrad` with `sign.(T)`
replaced by `S`), and brackets the exact loss:
`sum(abs, T) <= L_eps <= sum(abs, T) + n^2 * epsilon`.
"""
struct SmoothedEntryL1Objective{TA <: AbstractMatrix}
    A::TA
    epsilon::Float64
    function SmoothedEntryL1Objective(A::TA, epsilon::Real) where {TA <: AbstractMatrix}
        EntryL1Objective(A)                                   # the same input validation
        isfinite(epsilon) && epsilon > 0 || throw(ArgumentError(
            "epsilon must be finite and positive, got $epsilon"))
        return new{TA}(A, epsilon)
    end
end

# The one smoothed loss formula, shared by the cost kernel and the endpoint record.
function __smoothed_entry_l1_losses(T, epsilon)
    smoothed = sum(t -> sqrt(float(t)^2 + epsilon^2), T)
    return (entry_l1 = __entry_l1_losses(T).entry_l1, smoothed, epsilon, total = smoothed)
end

# Smoothed methods of the private driver interface, allocation-free on MotifWorkspace;
# GT holds S = T ./ sqrt.(T.^2 .+ epsilon^2). The allocating __egrad runs the same
# kernel on a fresh workspace.
__nonsmooth(::SmoothedEntryL1Objective) = false
__workspace(::SmoothedEntryL1Objective, Q) = MotifWorkspace(Q)
function __cost!(workspace, o::SmoothedEntryL1Objective, Q)
    __similarity!(workspace, o.A, Q)
    workspace.cost_evaluations[] += 1
    return __smoothed_entry_l1_losses(workspace.T, o.epsilon).total
end
function __egrad!(G, workspace, o::SmoothedEntryL1Objective, Q)
    __similarity!(workspace, o.A, Q)
    workspace.GT .= workspace.T ./ sqrt.(workspace.T .^ 2 .+ o.epsilon^2)
    __pullback!(G, workspace, o.A, Q)
    workspace.gradient_evaluations[] += 1
    return G
end
__endpoint_losses(o::SmoothedEntryL1Objective, T, Q) = __smoothed_entry_l1_losses(T, o.epsilon)
__egrad(o::SmoothedEntryL1Objective, Q) = __egrad!(similar(Q), __workspace(o, Q), o, Q)

# Stage smoothing parameters of `smoothing = :epsilon_continuation`, in order.
const EPSILON_CONTINUATION = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)

"""
    EntryL1Fit

Result of `fit_entry_l1`: `status` (`:ok` or `:all_failed`), the `selected` restart
index (or `nothing`), the raw `restarts` (`RestartRecord`s), one `certification` per
restart, the exact-L1 `objective`, the `solver` options, `nonsmooth = true` (the exact
L1 is nonsmooth), `subgradient_convention`, `smoothing`, and `stages`.

  - `smoothing = :none`: `restarts[k]` is restart k's one solve of the exact L1, with
    `losses = (entry_l1, total)`; `subgradient_convention = :sign_zero_is_zero` and
    `stages = nothing`.
  - `smoothing = :epsilon_continuation`: `stages[k]` holds restart k's stage records
    in order, `losses = (entry_l1, smoothed, epsilon, total = smoothed)`, ending at
    the last stage or at the first invalid one; `restarts[k] === last(stages[k])`.
    No subgradient is used (`subgradient_convention = :none`).

`certification[k]` is `:numerical_failure` for a named numerical failure and
`:stopped_uncertified` for every other stop, including `:gradient_tol`; it is
independent of validity. Under `:none` each record's `gradient_norm` is the norm of
the projected chosen subgradient, not a stationarity measure: it can be exactly zero
at a basis that is not a minimum. Under `:epsilon_continuation` it is the Riemannian
gradient norm of that stage's smooth `L_eps`: each stage stop is a smooth stop of
`L_eps`, and the exact-L1 endpoint stays uncertified.
"""
struct EntryL1Fit{R <: RestartRecord, O <: EntryL1Objective, S <: SolverOptions}
    status::Symbol
    selected::Union{Int, Nothing}
    restarts::Vector{R}
    certification::Vector{Symbol}
    objective::O
    solver::S
    nonsmooth::Bool
    subgradient_convention::Symbol
    smoothing::Symbol
    stages::Union{Nothing, Vector{Vector{R}}}
end

selected_restart(fit::EntryL1Fit) = fit.selected === nothing ? nothing : fit.restarts[fit.selected]

"""
    fit_entry_l1(A; starts, solver, smoothing)

Minimize the entrywise L1 norm of `T = Q' * A * Q` (see `entry_l1_losses`) over
orthogonal `Q`, from each explicit start in `starts`, with Riemannian conjugate
gradient (Manopt.jl) and the same validated, copied starts, failure records and RNG
contract as `fit_motif`. `solver` is required: the exact-L1 search has no budget in
the paper, and the paper's continuation budget (40n iterations per epsilon, Appendix
J, Table J1) is not a `SolverOptions` default. Returns an `EntryL1Fit`; the valid
restart of lowest final exact L1 loss is selected, ties to the lower index. The stored
`objective` owns a copy of `A`, shared by the restarts and continuation stages.

`smoothing` is required:

  - `:none` solves the exact L1 once per start, as described below.
  - `:epsilon_continuation` (the paper's Appendix J) solves the smooth
    `L_eps = sum(sqrt.(T.^2 .+ eps^2))` in five stages per start,
    eps = 1e-1, 1e-2, 1e-3, 1e-4, 1e-5; stage s starts at a copy of stage s - 1's
    endpoint, each stage is one solve with `solver` (`max_iterations` is the
    per-stage cap, and `max_time` likewise caps each stage), and a restart stops at its first invalid stage and is then
    invalid. Selection uses the exact L1 of the last stage's endpoint, not `L_eps`.
    The paper's settings (Riemannian gradient descent with backtracking, 40n
    iterations per epsilon) are `SolverOptions(max_iterations = 40n,
    gradient_tol = 1e-8, min_stepsize = 1e-10,
    coefficient = Manopt.SteepestDescentCoefficient())`, with the default Armijo
    line search, QR retraction and no time cap; the two tolerances are our choice.
    Adding `stepsize = PyManoptBacktrackingLinesearch(; retraction_method =
    Manifolds.QRRetraction())` uses the port of PyManopt's steepest-descent line
    search instead (see `SolverOptions`).
    Without `max_iterations = 40n` each stage inherits the default 10,000.

The feasible set is O(n): starts of either determinant sign are accepted, and each
endpoint must stay in its start's component. Negating a column of `Q` maps `T` to
`D * T * D` with `D` diagonal of signs, so the loss and the attainable values are the
same in both components; a pair of starts differing only by a column sign adds no
restart diversity.

The objective can be nonsmooth where an entry of `T` is zero. Under `:none` the solver
follows the chosen subgradient with `sign(0) = 0`; under either smoothing every stop
is reported as uncertified for the exact L1. In particular, at a planted sparse basis
the projected chosen subgradient can vanish exactly although the loss decreases along
some rotation, so a stop there is not a minimum. Under `:none` the gradient norm
(of the chosen subgradient) scales linearly with `A`; under `:epsilon_continuation`
it does not, since `S = T ./ sqrt.(T.^2 .+ eps^2)` depends on the scale of `T`
relative to eps.
"""
function fit_entry_l1(A; starts, solver::SolverOptions, smoothing)
    smoothing in (:none, :epsilon_continuation) || throw(ArgumentError(
        "smoothing must be :none or :epsilon_continuation, got $(repr(smoothing))"))
    objective = EntryL1Objective(copy(A))   # owned snapshot, shared by every stage
    n = size(objective.A, 1)
    manifold = Manifolds.OrthogonalMatrices(n)
    # Certification refers to the exact L1, which is nonsmooth under either smoothing.
    nonsmooth = __nonsmooth(objective)
    if smoothing == :none
        records = __fit_restarts(objective, starts, solver; manifold)
        stages = nothing
        selected = select_lowest_final_loss(records)
    else
        owned_starts = __validated_starts(starts, n, solver.orthogonality_tol; special = false)
        stages = map(enumerate(owned_starts)) do (k, start)
            stage(epsilon, Q) = __run_restart(SmoothedEntryL1Objective(objective.A, epsilon), manifold, k, Q, solver)
            history = [stage(first(EPSILON_CONTINUATION), start)]
            for epsilon in EPSILON_CONTINUATION[2:end]
                last(history).valid || break
                push!(history, stage(epsilon, copy(last(history).Q)))
            end
            history
        end
        records = last.(stages)
        # Lowest exact L1 among valid restarts; argmin keeps the first, the lower index.
        valid = findall(r -> r.valid, records)
        selected = isempty(valid) ? nothing : valid[argmin([records[k].losses.entry_l1 for k in valid])]
    end
    certification = Symbol[__certification(record, nonsmooth) for record in records]
    status = selected === nothing ? :all_failed : :ok
    return EntryL1Fit(status, selected, records, certification, objective, solver, nonsmooth,
        smoothing == :none ? :sign_zero_is_zero : :none, smoothing, stages)
end

"""
    sparsity_metrics(T; thresholds)

Pure sparsity summary of a finite real matrix `T`, separate from fitting and selection:

  - `entry_l1 = sum(abs, T)` and `frobenius = norm(T)`, over all entries;
  - `l1_over_frobenius = entry_l1 / frobenius`;
  - `thresholds`: the caller's relative thresholds, in the caller's order;
  - `counts[k]`: the number of entries with `abs(T[i, j]) / frobenius >= thresholds[k]`
    (inclusive);
  - `retained[k]`: the sum of `(abs(T[i, j]) / frobenius)^2` over those entries, the
    retained fraction of squared Frobenius energy.

`thresholds` is required (there is no default cutoff) and must be a nonempty
collection of finite positive real numbers, not `Bool`. When `frobenius == 0` the
normalized quantities are undefined: `l1_over_frobenius` is `missing`, and so is every
entry of `counts` and `retained`. Integer entries are promoted to floating point
before absolute values or squares.
"""
function sparsity_metrics(T::AbstractMatrix; thresholds)
    eltype(T) <: Real || throw(ArgumentError(
        "T must have real entries, got element type $(eltype(T))"))
    all(isfinite, T) || throw(ArgumentError("T must have only finite entries"))
    taus = collect(thresholds)
    isempty(taus) && throw(ArgumentError("thresholds must be a nonempty collection"))
    for tau in taus
        tau isa Real && !(tau isa Bool) && isfinite(tau) && tau > 0 || throw(ArgumentError(
            "thresholds must be finite positive real numbers (not Bool), got $(repr(tau))"))
    end
    Tf = float(T)
    entry_l1 = sum(abs, Tf)
    frobenius = norm(Tf)
    if iszero(frobenius)
        undefined = fill(missing, length(taus))
        return (; entry_l1, frobenius, l1_over_frobenius = missing, thresholds = taus,
            counts = undefined, retained = copy(undefined))
    end
    counts = [count(t -> abs(t) / frobenius >= tau, Tf) for tau in taus]
    retained = [sum((abs(t) / frobenius)^2 for t in Tf if abs(t) / frobenius >= tau; init = zero(frobenius))
                for tau in taus]
    return (; entry_l1, frobenius, l1_over_frobenius = entry_l1 / frobenius, thresholds = taus,
        counts, retained)
end
